"""
eval_strategy1.py - score B0, B1 and M1 on the same val crops and compare them per source image.

Default models (each checkpoint is found automatically in ELEC576/runs/<run>/):
    B0        the baseline checkpoint (no fine-tuning)
    B1_best   runs/b1/best_model.pt         B1_final  runs/b1/model_epoch_<last>.pt
    M1_best   runs/m1/best_model.pt         M1_final  runs/m1/model_epoch_<last>.pt
Add more with --extra LABEL=path/to/weights.pt (M1 vs plain backbone is detected from the weights).
Add the teammate's M2 with --m2 LABEL=path/to/checkpoint.pt (see models_m2.py; each crop gets the
measured in-focus PSF of its position, looked up by PSF_ID).

Metrics per crop, computed exactly like eval_baseline2.py (outputs clipped to [0,1], data range 1,
pytorch_msssim defaults, border 0): PSNR, MS-SSIM, SSIM, and the input (capture) PSNR.

Report (protocol order):
    1. each corner, (1,1) first: PSNR, MS-SSIM, share of images with MS-SSIM < 0.8,
       and which images each model rescues or breaks relative to B0
    2. corners (4) and the worst position
    3. seen (20) vs held-out (5) positions
    4. center and all 25
    paired differences per source image (M1 - B1, M1 - B0, B1 - B0), mean with 95% bootstrap CI
    parameters and full-frame runtime (--time)

Outputs in ELEC576/eval_results/strategy1/ (or --out_dir):
    per_crop_wide.csv  one row per crop, one column per model and metric
    report.txt / report.json
    grids_psnr.png     5x5 PSNR per model, and difference maps (held-out positions outlined)

Usage (from ELEC576_project/finetune):
    python ELEC576/eval_strategy1.py --time
    python ELEC576/eval_strategy1.py --extra M1_e30=ELEC576/runs/m1/model_epoch_29.pt
"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np

import elec576_paths as P

FAIL_MSSSIM = 0.8
CORNERS = [(1, 1), (1, 5), (5, 1), (5, 5)]


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=os.path.join(P.MANIFESTS, "val_infocus.csv"))
    ap.add_argument("--roots", default=os.path.join(P.MANIFESTS, "data_roots.json"))
    ap.add_argument("--query", default=None, help='Optional row filter, e.g. "Depth_um == -50"')
    ap.add_argument("--b0", default=P.B0_CHECKPOINT)
    ap.add_argument("--runs", nargs="*", default=["b1", "m1"], help="Run folders under ELEC576/runs/")
    ap.add_argument("--extra", nargs="*", default=[], help="More models as LABEL=path")
    ap.add_argument("--m2", nargs="*", default=[], help="M2 (PSF-conditioned) checkpoints as LABEL=path")
    ap.add_argument("--all_checkpoints", action="store_true",
                    help="Also score every model_epoch_N.pt of each run, labelled <RUN>_e<N> (for frontier plots)")
    ap.add_argument("--out_dir", default=os.path.join(P.HERE, "eval_results", "strategy1"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch_size", type=int, default=25)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time", action="store_true", help="Also time a 3072x3072 forward pass per model type")
    ap.add_argument("--limit", type=int, default=0, help="Debug: only the first N source images")
    return ap.parse_args()


# --------------------------------------------------------------------------- models

def last_epoch_file(run_dir):
    files = glob.glob(os.path.join(run_dir, "model_epoch_*.pt"))
    if not files:
        return None, None
    ep = {int(re.search(r"model_epoch_(\d+)\.pt$", f).group(1)): f for f in files}
    e = max(ep)
    return e, ep[e]


def collect_models(a):
    specs = [("B0", a.b0, "baseline checkpoint")]
    for run in a.runs:
        d = os.path.join(P.RUNS, run)
        if not os.path.isdir(d):
            print("warning: run folder %s not found, skipped" % d)
            continue
        hist = os.path.join(d, "history.csv")
        best_ep = None
        if os.path.isfile(hist):
            import pandas as pd
            h = pd.read_csv(hist)
            h = h[h.epoch >= 0]
            if len(h):
                best_ep = int(h.loc[h.val_loss.idxmin(), "epoch"])
        name = run.upper()
        specs.append((name + "_best", os.path.join(d, "best_model.pt"),
                      "lowest val loss (epoch %s)" % best_ep))
        if a.all_checkpoints:
            files = glob.glob(os.path.join(d, "model_epoch_*.pt"))
            for f in sorted(files, key=lambda f: int(re.search(r"model_epoch_(\d+)\.pt$", f).group(1))):
                ep = int(re.search(r"model_epoch_(\d+)\.pt$", f).group(1))
                specs.append(("%s_e%d" % (name, ep), f, "epoch %d" % ep))
        else:
            e, f = last_epoch_file(d)
            if f:
                specs.append((name + "_final", f, "epoch %d" % e))
    for item in a.extra:
        label, path = item.split("=", 1)
        specs.append((label, path, "extra"))
    for item in a.m2:
        label, path = item.split("=", 1)
        specs.append((label, path, "M2"))
    return specs


def load_model(path, device):
    import torch
    from models_m1 import PositionConditionedNet, build_backbone
    try:
        sd = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        sd = torch.load(path, map_location="cpu")
    if "model" in sd and isinstance(sd["model"], dict):     # a last.pt
        sd = sd["model"]
    is_m1 = any(k.startswith("encoder.") for k in sd)
    net = PositionConditionedNet(build_backbone()) if is_m1 else build_backbone()
    net.load_state_dict(sd)
    return net.to(device).eval(), ("M1" if is_m1 else "backbone")


def call(net, kind, meas, coords, psf_ids):
    if kind == "M1":
        return net(meas, coords)
    if kind == "M2":
        return net(meas, psf_ids)
    return net(meas)


# --------------------------------------------------------------------------- statistics

def boot_ci(d, n_boot, rng):
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def region_masks(df):
    rc = list(zip(df.GridRow, df.GridColumn))
    ring = np.maximum(np.abs(df.GridRow.values - 3), np.abs(df.GridColumn.values - 3))
    m = {"corner_%d%d" % c: np.array([x == c for x in rc]) for c in CORNERS}
    m["corners4"] = np.array([x in CORNERS for x in rc])
    m["seen20"] = df.Heldout.values == 0
    m["unseen5"] = df.Heldout.values == 1
    m["center"] = ring == 0
    m["all25"] = np.ones(len(df), dtype=bool)
    return m


def paired(df, a, b, metric, mask, n_boot, rng):
    """Per source image: mean over the region's positions of (a - b); then mean and CI over images."""
    sub = df[mask]
    d = (sub["%s_%s" % (metric, a)] - sub["%s_%s" % (metric, b)]).groupby(sub.SourceFilename).mean().values
    lo, hi = boot_ci(d, n_boot, rng)
    return {"mean": float(d.mean()), "ci95": [lo, hi], "median": float(np.median(d)),
            "share_better": float((d > 0).mean()), "n_images": int(len(d))}


# --------------------------------------------------------------------------- main

def main():
    a = get_args()
    import torch
    from torch.utils.data import DataLoader
    from pytorch_msssim import ms_ssim, ssim
    from manifest_dataset import ManifestDataset
    from models_m1 import count_params, sensor_coord_map

    device = torch.device(P.default_device(a.device))
    os.makedirs(a.out_dir, exist_ok=True)
    print("device %s: %s" % (device, torch.cuda.get_device_name(device)))

    specs = collect_models(a)
    models = {}
    info = {}
    for label, path, note in specs:
        if not os.path.isfile(path):
            print("warning: %s missing (%s), skipped" % (label, path))
            continue
        if note == "M2":
            from models_m2 import M2Net
            net, kind = M2Net(path, device), "M2"
            print("M2 code from %s, architecture from %s" % (net.source, net.arch_from))
        else:
            net, kind = load_model(path, device)
        models[label] = (net, kind)
        info[label] = {"path": path, "note": note, "type": kind, "params": count_params(net)}
        print("%-10s %-8s %8d params  %s  (%s)" % (label, info[label]["type"], info[label]["params"], path, note))

    runtime = {}
    if a.time:   # same settings for every model: cudnn.benchmark off, default TF32, warm-up first
        torch.backends.cudnn.benchmark = False
        big = torch.rand(1, 1, 3072, 3072, device=device)
        cmap = sensor_coord_map(620, 684, 3072, 3072, stride=8, device=device)
        for kind in ("backbone", "M1", "M2"):
            label = next((l for l in models if info[l]["type"] == kind), None)
            if label is None:
                continue
            net, kind_ = models[label]
            fn = (lambda: call(net, kind_, big, cmap, [13]))   # M2: center PSF, execution benchmark only
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            with torch.no_grad():
                for _ in range(3):
                    fn()
                torch.cuda.synchronize(device)
                ts = []
                for _ in range(20):
                    t = time.perf_counter()
                    fn()
                    torch.cuda.synchronize(device)
                    ts.append(time.perf_counter() - t)
            runtime[kind] = {"median_ms": 1e3 * float(np.median(ts)),
                             "peak_GiB": torch.cuda.max_memory_allocated(device) / 2 ** 30, "timed_with": label}
            print("runtime %s (%s): median %.1f ms, peak %.2f GiB"
                  % (kind, label, runtime[kind]["median_ms"], runtime[kind]["peak_GiB"]))
        del big
        torch.cuda.empty_cache()

    ds = ManifestDataset(a.manifest, a.roots, query=a.query)
    if a.limit:
        keep = list(dict.fromkeys(ds.rows.SourceFilename))[:a.limit]
        ds.rows = ds.rows[ds.rows.SourceFilename.isin(keep)]
        ds.coords = ds.coords[ds.rows.index.values]
        ds.rows = ds.rows.reset_index(drop=True)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers,
                        pin_memory=True)
    print("%d crops from %s%s" % (len(ds), a.manifest, (" where " + a.query) if a.query else ""), flush=True)
    psf_id = ds.rows.PSF_ID.values.astype(int)
    for label, (net, kind) in models.items():
        if kind == "M2":
            net.check_positions(ds.rows)

    torch.backends.cudnn.benchmark = True
    cols = {k: np.zeros(len(ds)) for k in ["psnr_in", "msssim_in"]}
    for label in models:
        for m in ("psnr", "msssim", "ssim"):
            cols["%s_%s" % (m, label)] = np.zeros(len(ds))

    def scores(pred, gt):
        mse = ((pred - gt) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
        return (10 * torch.log10(1.0 / mse), ms_ssim(pred, gt, data_range=1.0, size_average=False),
                ssim(pred, gt, data_range=1.0, size_average=False))

    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            idx = batch["idx"].numpy()
            meas = batch["meas"].to(device, non_blocking=True)
            gt = batch["im_gt"].to(device, non_blocking=True)
            coords = batch["coords"].to(device, non_blocking=True)
            p, ms, _ = scores(meas, gt)
            cols["psnr_in"][idx], cols["msssim_in"][idx] = p.cpu().numpy(), ms.cpu().numpy()
            for label, (net, kind) in models.items():
                out = call(net, kind, meas, coords, psf_id[idx]).clamp(0, 1)
                for name, v in zip(("psnr", "msssim", "ssim"), scores(out, gt)):
                    cols["%s_%s" % (name, label)][idx] = v.cpu().numpy()
            print("evaluated %d / %d crops (%.0fs)" % (idx[-1] + 1, len(ds), time.time() - t0), end="\r")
    print()

    df = ds.rows[["SourceFilename", "Filename", "GridRow", "GridColumn", "Heldout", "Depth_um"]].copy()
    for k, v in cols.items():
        df[k] = v
    df.to_csv(os.path.join(a.out_dir, "per_crop_wide.csv"), index=False)
    build_report(df, info, runtime, a)


def build_report(df, info, runtime, a):
    rng = np.random.default_rng(a.seed)
    labels = list(info)
    masks = region_masks(df)
    pairs = []
    for l in labels:
        if l.startswith("M1"):
            twin = "B1" + l[2:]
            pairs += [(l, twin)] if twin in labels else []
            pairs += [(l, "B0")]
        elif l.startswith("B1") or info[l]["type"] == "M2":
            pairs += [(l, "B0")]
    rep = {"manifest": a.manifest, "query": a.query, "n_crops": len(df),
           "n_images": int(df.SourceFilename.nunique()), "models": info, "runtime": runtime,
           "regions": {}, "paired": {}, "failures": {}, "worst_position": {}}

    for reg, mk in masks.items():
        if not mk.any():
            continue
        rep["regions"][reg] = {l: {"psnr": float(df.loc[mk, "psnr_" + l].mean()),
                                   "msssim": float(df.loc[mk, "msssim_" + l].mean()),
                                   "fail_share": float((df.loc[mk, "msssim_" + l] < FAIL_MSSSIM).mean())}
                               for l in labels}
        rep["paired"][reg] = {"%s - %s" % (x, y): {m: paired(df, x, y, m, mk, a.n_boot, rng)
                                                  for m in ("psnr", "msssim")} for x, y in pairs}
    for c in CORNERS:
        reg = "corner_%d%d" % c
        mk = masks[reg]
        if not mk.any():
            continue
        f0 = df.loc[mk, "msssim_B0"].values < FAIL_MSSSIM
        rep["failures"][reg] = {}
        for l in labels:
            if l == "B0":
                continue
            fl = df.loc[mk, "msssim_" + l].values < FAIL_MSSSIM
            rep["failures"][reg][l] = {"B0_fail": int(f0.sum()), "model_fail": int(fl.sum()),
                                       "rescued": int((f0 & ~fl).sum()), "broken": int((~f0 & fl).sum())}
    pos = df.groupby(["GridRow", "GridColumn"])
    for l in labels:
        pm = pos["psnr_" + l].mean()
        rep["worst_position"][l] = {"position": [int(i) for i in pm.idxmin()], "psnr": float(pm.min())}
    with open(os.path.join(a.out_dir, "report.json"), "w") as f:
        json.dump(rep, f, indent=2)

    L = ["Strategy 1 evaluation: %d crops, %d source images (%s%s)"
         % (len(df), rep["n_images"], os.path.basename(a.manifest), (", " + a.query) if a.query else ""), ""]
    L.append("Models:")
    for l in labels:
        L.append("  %-10s %-8s %8d params  %s" % (l, info[l]["type"], info[l]["params"], info[l]["note"]))
    order = ["corner_11", "corner_15", "corner_51", "corner_55", "corners4", "seen20", "unseen5", "center", "all25"]
    L += ["", "Mean PSNR (dB) / MS-SSIM / share of crops with MS-SSIM < %.1f" % FAIL_MSSSIM]
    L.append("  %-10s" % "region" + "".join("%22s" % l for l in labels))
    for reg in order:
        if reg in rep["regions"]:
            r = rep["regions"][reg]
            L.append("  %-10s" % reg + "".join("%9.2f %6.4f %5.1f%%" % (r[l]["psnr"], r[l]["msssim"],
                                                                         100 * r[l]["fail_share"]) for l in labels))
    L += ["", "Worst position: " + ", ".join("%s (%d,%d) %.2f dB" % (l, *rep["worst_position"][l]["position"],
                                                                     rep["worst_position"][l]["psnr"]) for l in labels)]
    L += ["", "Failures (MS-SSIM < %.1f) at each corner vs B0: model fails / B0 fails, rescued, broken" % FAIL_MSSSIM]
    for reg, d in rep["failures"].items():
        L.append("  %s: " % reg + "; ".join("%s %d/%d, +%d -%d" % (l, v["model_fail"], v["B0_fail"], v["rescued"],
                                                                   v["broken"]) for l, v in d.items()))
    L += ["", "Paired differences per source image: mean [95% CI], share of images better"]
    for reg in order:
        if reg not in rep["paired"]:
            continue
        L.append("  %s" % reg)
        for pr, d in rep["paired"][reg].items():
            ps, ms = d["psnr"], d["msssim"]
            L.append("    %-20s PSNR %+7.3f dB [%+7.3f, %+7.3f] %3.0f%% | MS-SSIM %+8.4f [%+8.4f, %+8.4f] %3.0f%%"
                     % (pr, ps["mean"], ps["ci95"][0], ps["ci95"][1], 100 * ps["share_better"],
                        ms["mean"], ms["ci95"][0], ms["ci95"][1], 100 * ms["share_better"]))
    if runtime:
        L += ["", "Full-frame 3072x3072 (cudnn.benchmark off, same for all): " +
              "; ".join("%s %.1f ms, %.2f GiB" % (k, v["median_ms"], v["peak_GiB"]) for k, v in runtime.items())]
    L += ["", "Note: held-out (unseen5) positions were never used to train the conditioning, but the B0 backbone "
              "saw all 25 PSFs during its original training (without position input)."]
    txt = "\n".join(L) + "\n"
    with open(os.path.join(a.out_dir, "report.txt"), "w") as f:
        f.write(txt)
    print(txt)

    if len(labels) > 8:
        print("%d models - skipped grids_psnr.png (too many panels); use frontier.py for checkpoint sweeps"
              % len(labels))
        return
    try:
        plot_grids(df, labels, pairs, a.out_dir)
    except ImportError:
        print("matplotlib not installed - skipped grids_psnr.png")


def plot_grids(df, labels, pairs, out_dir, fname="grids_psnr.png"):
    """Two rows: absolute PSNR per model, then model differences. Each row shares ONE colour scale
    (robust range, with arrows on the colourbar for values beyond it), so panels compare directly."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from matplotlib.patches import Rectangle

    def grid(col):
        g = np.full((5, 5), np.nan)
        for (r, c), v in df.groupby(["GridRow", "GridColumn"])[col].mean().items():
            g[r - 1, c - 1] = v
        return g

    held = df[df.Heldout == 1][["GridRow", "GridColumn"]].drop_duplicates().values
    absol = [("%s" % l, grid("psnr_" + l)) for l in labels]
    diffs = [("%s - %s" % (x, y), grid("psnr_" + x) - grid("psnr_" + y)) for x, y in pairs]
    a_all = np.concatenate([g.ravel() for _, g in absol])
    a_all = a_all[~np.isnan(a_all)]
    vmin, vmax = np.percentile(a_all, 5), a_all.max()
    d_all = np.abs(np.concatenate([g.ravel() for _, g in diffs])) if diffs else np.array([1.0])
    dlim = max(np.percentile(d_all[~np.isnan(d_all)], 95), 0.1)

    ncol = max(len(absol), len(diffs))
    fig = plt.figure(figsize=(3.0 * ncol + 1.2, 6.9))
    gs = gridspec.GridSpec(2, ncol + 1, width_ratios=[1] * ncol + [0.07], wspace=0.15, hspace=0.32)
    rows = [(absol, "viridis", vmin, vmax, "%.2f", "min", "PSNR (dB), shared scale"),
            (diffs, "RdBu", -dlim, dlim, "%+.2f", "both", "PSNR difference (dB), shared scale")]
    for ri, (panels, cmap, lo, hi, fmt, ext, cblabel) in enumerate(rows):
        im = None
        for ci, (title, g) in enumerate(panels):
            ax = fig.add_subplot(gs[ri, ci])
            im = ax.imshow(g, cmap=cmap, vmin=lo, vmax=hi)
            for i in range(5):
                for j in range(5):
                    if np.isnan(g[i, j]):
                        continue
                    t = (g[i, j] - lo) / (hi - lo)
                    dark = t < 0.45 if cmap == "viridis" else abs(t - 0.5) > 0.32
                    ax.text(j, i, fmt % g[i, j], ha="center", va="center", fontsize=6.5,
                            color="white" if dark else "black")
            for r, c in held:
                ax.add_patch(Rectangle((c - 1.5, r - 1.5), 1, 1, fill=False, ec="k", lw=1.3, ls="--"))
            ax.set_title(title, fontsize=9)
            ax.set_xticks(range(5))
            ax.set_xticklabels(range(1, 6), fontsize=7)
            ax.set_yticks(range(5))
            ax.set_yticklabels(range(1, 6), fontsize=7)
        if im is not None:
            cb = fig.colorbar(im, cax=fig.add_subplot(gs[ri, ncol]), extend=ext)
            cb.set_label(cblabel, fontsize=8)
            cb.ax.tick_params(labelsize=7)
    fig.suptitle("Mean PSNR per grid position (rows = grid row, columns = grid column; dashed = held-out). "
                 "Values beyond the colour range are shown by the colourbar arrows.", fontsize=9)
    fig.savefig(os.path.join(out_dir, fname), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
