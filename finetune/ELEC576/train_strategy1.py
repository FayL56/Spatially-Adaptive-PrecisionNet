"""
train_strategy1.py - fine-tune B1 (no position input) or M1 (position-conditioned) from B0.

One script for both, so everything except the conditioning is identical (protocol: "held fixed"):

    data       manifests/train_manifest.csv: 20 seen positions, 0 um + 20% other-depth crops
    selection  loss on manifests/val_infocus.csv at seen positions only (Heldout == 0)
    loss       lambda_L2 * MSE + lambda_L1 * L1  (baseline: 1.0 and 0.2)
    optimizer  Adam; backbone at --lr_backbone (B1 and M1 alike), new M1 layers at --lr_new
    schedule   --schedule constant | cosine (per epoch), same for both models
    init       B0 checkpoint; M1's new layers are zero-initialized (checked at start)

Outputs in ELEC576/runs/<label>/:
    args.json      all settings + parameter counts
    history.csv    per epoch: losses, val PSNR, LR, minutes; for M1 also gamma/beta statistics
    best_model.pt  weights at the lowest val loss so far (this is what gets evaluated)
    model_epoch_<N>.pt every --save_every epochs, and the final epoch
    last.pt        full state (model, optimizer, scheduler, RNG) -> continue with --resume

Usage (from ELEC576_project/finetune):
    # smoke test (~2 min): a few steps of each, checks data, identity at init, saving, resume
    python ELEC576/train_strategy1.py --model m1 --label smoke_m1 --epochs 2 --max_steps 30 --max_val_batches 10
    python ELEC576/train_strategy1.py --model m1 --label smoke_m1 --epochs 3 --max_steps 30 --max_val_batches 10 --resume ELEC576/runs/smoke_m1/last.pt
    # full runs, detached, one after the other on GPU 1:
    python ELEC576/detach_launch.py --log ELEC576/runs/m1/train.log -- python -u ELEC576/train_strategy1.py --model m1 --label m1
    python ELEC576/detach_launch.py --log ELEC576/runs/b1/train.log -- python -u ELEC576/train_strategy1.py --model b1 --label b1
"""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np

import elec576_paths as P


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["m1", "b1"], required=True)
    p.add_argument("--label", required=True, help="Run name; outputs go to ELEC576/runs/<label>/")
    p.add_argument("--train_manifest", default=os.path.join(P.MANIFESTS, "train_manifest.csv"))
    p.add_argument("--val_manifest", default=os.path.join(P.MANIFESTS, "val_infocus.csv"))
    p.add_argument("--roots", default=os.path.join(P.MANIFESTS, "data_roots.json"))
    p.add_argument("--b0", default=P.B0_CHECKPOINT)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=20)
    p.add_argument("--lr_backbone", type=float, default=1e-5)
    p.add_argument("--lr_new", type=float, default=1e-4, help="M1 conditioning layers only")
    p.add_argument("--schedule", choices=["constant", "cosine"], default="constant")
    p.add_argument("--freeze_backbone", action="store_true",
                   help="M1 only: train just the position encoder and heads; B0's weights stay fixed")
    p.add_argument("--coord_jitter", type=float, default=0.0,
                   help="M1 only: std of Gaussian noise added to training coordinates (normalized units; "
                        "grid spacing is about 0.5). Encourages smooth behaviour between grid points.")
    p.add_argument("--lambda_L2", type=float, default=1.0)
    p.add_argument("--lambda_L1", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None,
                   help="Default: GPU 1 (GPU 0 drives the display); cuda:0 if CUDA_VISIBLE_DEVICES is set")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--resume", default=None, help="Path to a last.pt to continue from")
    p.add_argument("--max_steps", type=int, default=0, help="Debug: stop each epoch after N steps")
    p.add_argument("--max_val_batches", type=int, default=0, help="Debug: validate on N batches only")
    return p.parse_args()


def seed_everything(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init(worker_id):
    import torch
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def torch_load(path, device):
    import torch
    try:
        return torch.load(path, map_location=device, weights_only=False)   # our own files only
    except TypeError:                                                      # older torch
        return torch.load(path, map_location=device)


def main():
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from manifest_dataset import ManifestDataset, normalize_coords
    from models_m1 import PositionConditionedNet, load_b0, count_params

    args = get_args()
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    args.device = P.default_device(args.device)
    device = torch.device(args.device)
    print("device %s: %s" % (args.device, torch.cuda.get_device_name(device)))
    run_dir = os.path.join(P.RUNS, args.label)
    os.makedirs(run_dir, exist_ok=True)
    print("original code + B0 from: %s" % P.ORIG_FINETUNE)
    print("run folder: %s" % run_dir, flush=True)

    # ---------------- data
    train_set = ManifestDataset(args.train_manifest, args.roots)
    if train_set.rows.Heldout.any():
        raise SystemExit("Training manifest contains held-out positions")
    val_set = ManifestDataset(args.val_manifest, args.roots, query="Heldout == 0")
    overlap = set(train_set.rows.SourceFilename) & set(val_set.rows.SourceFilename)
    if overlap:
        raise SystemExit("%d source images are in both train and val" % len(overlap))
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    common = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True,
                  worker_init_fn=worker_init, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, generator=gen, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    print("train: %d crops, %d steps/epoch | val (seen positions): %d crops"
          % (len(train_set), len(train_loader), len(val_set)))
    print(train_set.rows.groupby(["Root", "Depth_um"]).size().to_string(), flush=True)

    # all 25 calibration points (seen + held-out), only for M1 modulation statistics
    allpos = ManifestDataset(args.val_manifest, args.roots, check_files=False).rows \
        .drop_duplicates(["GridRow", "GridColumn"])
    gx, gy = normalize_coords(allpos.SensorX_px.values, allpos.SensorY_px.values)
    grid_coords = torch.from_numpy(np.stack([gx, gy], 1)).to(device)

    # ---------------- model
    if args.model == "b1" and (args.freeze_backbone or args.coord_jitter):
        raise SystemExit("--freeze_backbone and --coord_jitter only apply to --model m1")
    backbone = load_b0(args.b0)
    if args.model == "m1":
        model = PositionConditionedNet(backbone)
        if args.freeze_backbone:
            for prm in model.backbone_parameters():
                prm.requires_grad_(False)
            groups = [{"params": model.new_parameters(), "lr": args.lr_new}]
        else:
            groups = [{"params": model.backbone_parameters(), "lr": args.lr_backbone},
                      {"params": model.new_parameters(), "lr": args.lr_new}]
    else:
        model = backbone
        groups = [{"params": list(model.parameters()), "lr": args.lr_backbone}]
    model.to(device)
    n_total = count_params(model)
    n_added = n_total - count_params(backbone)          # 0 for B1, 88,064 for M1
    n_trainable = sum(prm.numel() for prm in model.parameters() if prm.requires_grad)
    print("model %s: %d params (%d added, %d trainable), init from %s"
          % (args.model, n_total, n_added, n_trainable, args.b0), flush=True)
    if args.model == "m1":
        print("freeze_backbone=%s, coord_jitter=%g" % (args.freeze_backbone, args.coord_jitter), flush=True)

    optimizer = torch.optim.Adam(groups)
    if args.schedule == "cosine":
        lr_lambda = lambda e: 0.5 * (1 + math.cos(math.pi * e / args.epochs))   # noqa: E731
    else:
        lr_lambda = lambda e: 1.0                                               # noqa: E731
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def loss_fn(out, gt):  # same terms as models/loss_L1L2.GLoss with the baseline's lambdas
        return args.lambda_L2 * F.mse_loss(out, gt) + args.lambda_L1 * F.l1_loss(out, gt)

    def forward(batch, train=False):
        meas = batch["meas"].to(device, non_blocking=True)
        if args.model == "m1":
            coords = batch["coords"].to(device, non_blocking=True)
            if train and args.coord_jitter > 0:
                coords = coords + args.coord_jitter * torch.randn_like(coords)
            return model(meas, coords)
        return model(meas)

    def validate():
        model.eval()
        tot, psnr_sum, n = 0.0, 0.0, 0
        with torch.no_grad():
            for k, batch in enumerate(val_loader):
                if args.max_val_batches and k >= args.max_val_batches:
                    break
                out = forward(batch)
                gt = batch["im_gt"].to(device, non_blocking=True)
                tot += loss_fn(out, gt).item() * gt.shape[0]
                mse = ((out.clamp(0, 1) - gt) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
                psnr_sum += (10 * torch.log10(1.0 / mse)).sum().item()
                n += gt.shape[0]
        model.train()
        return tot / n, psnr_sum / n

    def mod_stats():
        if args.model != "m1":
            return {}
        return {k: round(v, 6) for k, v in model.modulation_stats(grid_coords).items()}

    # ---------------- resume or start
    start_epoch, best_val, best_epoch, history = 0, float("inf"), None, []
    if args.resume:
        ck = torch_load(args.resume, "cpu")
        if ck["args"]["model"] != args.model:
            raise SystemExit("Checkpoint is a %s run, not %s" % (ck["args"]["model"], args.model))
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch, best_val, best_epoch, history = ck["epoch"] + 1, ck["best_val"], ck["best_epoch"], ck["history"]
        torch.set_rng_state(ck["torch_rng"])
        gen.set_state(ck["loader_rng"])
        np.random.set_state(ck["numpy_rng"])
        random.setstate(ck["python_rng"])
        print("resumed from %s; continuing at epoch %d (best so far: epoch %s, val loss %.6f)"
              % (args.resume, start_epoch, best_epoch, best_val), flush=True)
    else:
        if args.model == "m1":   # zero-initialized heads -> M1 must reproduce B0 exactly
            model.eval()
            with torch.no_grad():
                b = next(iter(val_loader))
                meas, coords = b["meas"][:4].to(device), b["coords"][:4].to(device)
                diff = (model(meas, coords) - model(meas)).abs().max().item()
            model.train()
            print("identity check at init: max |M1 - B0| = %.3g" % diff, flush=True)
            if diff > 1e-6:
                raise SystemExit("M1 does not reproduce B0 at initialization")
        v_loss, v_psnr = validate()
        row = dict(epoch=-1, lr_backbone=args.lr_backbone, train_loss=float("nan"), val_loss=v_loss,
                   val_psnr=v_psnr, minutes=0.0, **mod_stats())
        history.append(row)
        print("epoch -1 (init = B0): val loss %.6f, val PSNR %.3f dB" % (v_loss, v_psnr), flush=True)
    with open(os.path.join(run_dir, "args.json"), "w") as f:
        json.dump(dict(vars(args), n_params=n_total, n_params_added=n_added, n_params_trainable=n_trainable,
                       original_finetune=P.ORIG_FINETUNE), f, indent=2)

    # ---------------- train
    model.train()
    for epoch in range(start_epoch, args.epochs):
        t0, run_loss, steps = time.time(), 0.0, 0
        lr_now = optimizer.param_groups[0]["lr"]
        for step, batch in enumerate(train_loader):
            if args.max_steps and step >= args.max_steps:
                break
            out = forward(batch, train=True)
            loss = loss_fn(out, batch["im_gt"].to(device, non_blocking=True))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            run_loss += loss.item()
            steps += 1
            if step % 200 == 0:
                el = (time.time() - t0) / 60
                eta = el / (step + 1) * (len(train_loader) - step - 1) if not args.max_steps else 0
                print("epoch %d step %d/%d loss %.6f (%.1f min, epoch ETA %.0f min)"
                      % (epoch, step, len(train_loader), loss.item(), el, eta), flush=True)
        scheduler.step()
        v_loss, v_psnr = validate()
        minutes = (time.time() - t0) / 60
        row = dict(epoch=epoch, lr_backbone=lr_now, train_loss=run_loss / max(steps, 1), val_loss=v_loss,
                   val_psnr=v_psnr, minutes=minutes, **mod_stats())
        history.append(row)
        improved = v_loss < best_val
        if improved:
            best_val, best_epoch = v_loss, epoch
            torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))
        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
            torch.save(model.state_dict(), os.path.join(run_dir, "model_epoch_%d.pt" % epoch))
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch, "best_val": best_val,
                    "best_epoch": best_epoch, "history": history, "torch_rng": torch.get_rng_state(),
                    "loader_rng": gen.get_state(), "numpy_rng": np.random.get_state(),
                    "python_rng": random.getstate(), "args": vars(args)},
                   os.path.join(run_dir, "last.pt"))
        fields = []
        for r in history:
            fields += [k for k in r if k not in fields]
        with open(os.path.join(run_dir, "history.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(history)
        extra = ""
        if args.model == "m1":
            extra = "  |gamma| %.4f (pos std %.4f)" % (row["gamma_abs"], row["gamma_pos_std"])
        print("epoch %d done in %.1f min: train %.6f, val loss %.6f, val PSNR %.3f dB%s%s"
              % (epoch, minutes, row["train_loss"], v_loss, v_psnr, extra, "  (best)" if improved else ""),
              flush=True)
    print("finished; best epoch %s, val loss %.6f -> %s"
          % (best_epoch, best_val, os.path.join(run_dir, "best_model.pt")), flush=True)


if __name__ == "__main__":
    main()
