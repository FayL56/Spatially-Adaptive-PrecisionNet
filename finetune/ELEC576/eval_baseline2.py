"""
eval_baseline2.py - region-wise image-quality evaluation of PrecisionNet across the 5x5 FOV grid.

Runs a checkpoint on one split of the dataset described by dataset_metadata.csv and reports
PSNR and MS-SSIM (main metrics), plus SSIM and input-vs-GT reference values, broken down by
FOV region:
    center  = grid position (3,3)
    inner8  = ring 1 around the center
    outer16 = ring 2 (the FOV border), with corners4 / edges12 as sub-groups

Outputs (in --out_dir):
    per_crop.csv        one row per evaluated crop (all metrics + grid/sensor info)
    region_summary.csv  mean / median / std per region and metric
    grid_<metric>.csv   5x5 table of position means
    heatmaps.png        5x5 heatmaps of PSNR, MS-SSIM and PSNR gain over the input
    summary.txt/.json   region table, paired center-vs-ring deltas with bootstrap CIs,
                        uniformity stats, runtime

Lives in finetune/ELEC576/. It imports the existing model code from finetune/models/ without
modifying it, and by default writes results to finetune/ELEC576/eval_results/<label>/.

Usage (from the finetune folder):
    python ELEC576/eval_baseline2.py --limit 50 --time_size 0 --label smoke
    python ELEC576/eval_baseline2.py --label baseline

    # recompute summaries from an existing per_crop.csv (no GPU / torch needed):
    python ELEC576/eval_baseline2.py --summarize_only ELEC576/eval_results/baseline/per_crop.csv --label baseline
"""
import argparse
import csv
import json
import os
import time

import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))           # .../finetune/ELEC576
FINETUNE = os.path.dirname(HERE)                             # .../finetune
if FINETUNE not in sys.path:
    sys.path.insert(0, FINETUNE)                             # so `import models.*` finds finetune/models

DEFAULT_DATA_ROOT = ("C:/Users/fayl/PV_V2_calib/PV_v2/ELEC576_project/forwardModel/Training_Data/"
                     "ELEC576_realPSF_center_infocus_coordinate/")

METRICS = ["psnr", "msssim", "ssim", "mse", "psnr_in", "msssim_in", "ssim_in", "psnr_gain"]
MAIN_METRICS = ["psnr", "msssim"]
REGIONS = ["center", "inner8", "outer16", "corners4", "edges12", "all25"]


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", default=os.path.join(DEFAULT_DATA_ROOT, "dataset_metadata.csv"),
                   help="Default: dataset_metadata.csv inside the default data root.")
    p.add_argument("--data_root", default=DEFAULT_DATA_ROOT,
                   help="Folder that CapturePath / GroundTruthPath in the CSV are relative to "
                        "(contains train_capture_select/, val_groundtruth_select/, ...).")
    p.add_argument("--model_dir", default=os.path.join(FINETUNE, "saved_data", "finetuned_20261030_probe3"))
    p.add_argument("--ckpt", default="model.pt")
    p.add_argument("--split", default="val")
    p.add_argument("--depth", type=float, default=0.0)
    p.add_argument("--out_dir", default=None,
                   help="Default: finetune/ELEC576/eval_results/<label>/")
    p.add_argument("--label", default="baseline", help="Model name recorded in the outputs.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch_size", type=int, default=25)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--border", type=int, default=0,
                   help="Pixels excluded from each side before computing metrics (e.g. 16).")
    p.add_argument("--n_boot", type=int, default=2000, help="Bootstrap resamples for delta CIs.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time_size", type=int, default=3072,
                   help="Square input size for the runtime benchmark; 0 skips it.")
    p.add_argument("--time_runs", type=int, default=20)
    p.add_argument("--limit", type=int, default=0,
                   help="Debugging: evaluate only the first N source images, each at all its grid positions "
                        "(N*25 crops), so every region is represented.")
    p.add_argument("--summarize_only", default=None,
                   help="Path to an existing per_crop.csv; skips inference and only rebuilds summaries.")
    return p.parse_args()


# --------------------------------------------------------------------------- metadata / regions

def read_metadata(path, split, depth):
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f)
                if r["Split"] == split and abs(float(r["Depth_um"]) - depth) < 1e-6]
    if not rows:
        raise SystemExit("No rows for split=%r depth=%g in %s" % (split, depth, path))
    return rows


def assign_region(row, n_rows=5, n_cols=5):
    r, c = int(row["GridRow"]), int(row["GridColumn"])
    cr, cc = (n_rows + 1) // 2, (n_cols + 1) // 2
    dr, dc = abs(r - cr), abs(c - cc)
    ring = max(dr, dc)
    is_corner = ring == 2 and dr == 2 and dc == 2
    return ring, is_corner


def region_masks(ring, corner):
    return {
        "center": ring == 0,
        "inner8": ring == 1,
        "outer16": ring == 2,
        "corners4": corner,
        "edges12": (ring == 2) & ~corner,
        "all25": np.ones_like(ring, dtype=bool),
    }


def resolve(root, rel):
    return os.path.join(root, *rel.replace("\\", "/").split("/"))


# --------------------------------------------------------------------------- inference

class EvalSet(object):
    """Map-style dataset (module level so Windows DataLoader workers can pickle it)."""

    def __init__(self, rows, root):
        self.rows, self.root = rows, root

    def __len__(self):
        return len(self.rows)

    def _load(self, rel):
        import skimage.io
        import torch
        path = resolve(self.root, rel)
        if not os.path.isfile(path):
            raise FileNotFoundError("Missing image: %s (check --data_root)" % path)
        im = skimage.io.imread(path)
        if im.dtype != np.uint8 or im.ndim != 2:
            raise ValueError("Expected 2-D uint8 PNG (training divides by 255), got %s %s for %s"
                             % (im.dtype, im.shape, rel))
        return torch.from_numpy(im.astype("float32") / 255.).unsqueeze(0)  # same as models/dataset.py

    def __getitem__(self, i):
        r = self.rows[i]
        return self._load(r["CapturePath"]), self._load(r["GroundTruthPath"]), i


def run_eval(args, rows):
    import torch
    from torch.utils.data import DataLoader
    from pytorch_msssim import ms_ssim, ssim
    import models.ensemble as ensemble
    from models.resunet_vb2 import ResUnet_VB

    torch.backends.cudnn.benchmark = True

    device = torch.device(args.device)
    model = ensemble.MyEnsemble(ResUnet_VB(channels=1, dim=16, out_dim=1, dim_mults=(1, 2, 4, 8),
                                           resnet_block_groups=8))
    ckpt = os.path.join(args.model_dir, args.ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print("Loaded %s (%.2fM params)" % (ckpt, n_params / 1e6))

    loader = DataLoader(EvalSet(rows, args.data_root), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    b = args.border

    def crop(x):
        return x[..., b:x.shape[-2] - b, b:x.shape[-1] - b] if b > 0 else x

    def scores(pred, gt):
        mse = ((pred - gt) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
        return (mse, 10 * torch.log10(1.0 / mse),
                ms_ssim(pred, gt, data_range=1.0, size_average=False),
                ssim(pred, gt, data_range=1.0, size_average=False))

    records, t0 = [], time.time()
    with torch.no_grad():
        for meas, gt, idx in loader:
            meas, gt = meas.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            out = model(meas).clamp(0, 1)  # same clipping as the inference notebook
            out, gt_c, meas_c = crop(out), crop(gt), crop(meas)
            if min(out.shape[-2:]) <= 160:
                raise ValueError("MS-SSIM (5 scales, 11px window) needs crops > 160 px per side; "
                                 "got %s. Reduce --border." % (tuple(out.shape[-2:]),))
            mse, psnr, msss, ss = [t.cpu().numpy() for t in scores(out, gt_c)]
            _, psnr_in, msss_in, ss_in = [t.cpu().numpy() for t in scores(meas_c, gt_c)]
            for k, i in enumerate(idx.tolist()):
                r = rows[i]
                ring, corner = assign_region(r)
                records.append({
                    "Filename": r["Filename"], "SourceFilename": r["SourceFilename"],
                    "PSF_ID": int(r["PSF_ID"]), "GridRow": int(r["GridRow"]),
                    "GridColumn": int(r["GridColumn"]), "SensorX_px": int(r["SensorX_px"]),
                    "SensorY_px": int(r["SensorY_px"]), "Depth_um": float(r["Depth_um"]),
                    "ring": ring, "corner": int(corner),
                    "psnr": float(psnr[k]), "msssim": float(msss[k]), "ssim": float(ss[k]),
                    "mse": float(mse[k]), "psnr_in": float(psnr_in[k]),
                    "msssim_in": float(msss_in[k]), "ssim_in": float(ss_in[k]),
                    "psnr_gain": float(psnr[k] - psnr_in[k]),
                })
            print("evaluated %d / %d crops (%.0fs)" % (len(records), len(rows), time.time() - t0), end="\r")
    print()

    runtime = None
    if args.time_size > 0:
        runtime = time_full_frame(model, device, args.time_size, args.time_runs)
        runtime["n_params"] = n_params
    return records, runtime


def time_full_frame(model, device, size, runs):
    import torch
    x = torch.rand(1, 1, size, size, device=device)
    times = []
    with torch.no_grad():
        for _ in range(3):  # warm-up (cudnn autotuning, allocator)
            model(x)
        torch.cuda.synchronize(device)
        for _ in range(runs):
            t = time.perf_counter()
            model(x)
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t)
    peak = torch.cuda.max_memory_allocated(device) / 2 ** 30
    res = {"input_size": size, "runs": runs, "median_s": float(np.median(times)),
           "p10_s": float(np.percentile(times, 10)), "p90_s": float(np.percentile(times, 90)),
           "peak_mem_GiB": float(peak)}
    print("Runtime %dx%d: median %.1f ms (p10 %.1f, p90 %.1f), peak mem %.2f GiB"
          % (size, size, 1e3 * res["median_s"], 1e3 * res["p10_s"], 1e3 * res["p90_s"], peak))
    return res


# --------------------------------------------------------------------------- summaries

def write_csv(path, records, fields=None):
    fields = fields or list(records[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


def read_per_crop(path):
    with open(path, newline="") as f:
        recs = list(csv.DictReader(f))
    for r in recs:
        for k in ["PSF_ID", "GridRow", "GridColumn", "SensorX_px", "SensorY_px", "ring", "corner"]:
            r[k] = int(r[k])
        for k in METRICS + ["Depth_um"]:
            r[k] = float(r[k])
    return recs


def summarize(records, args, runtime=None):
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    ring = np.array([r["ring"] for r in records])
    corner = np.array([bool(r["corner"]) for r in records])
    gr = np.array([r["GridRow"] for r in records])
    gc = np.array([r["GridColumn"] for r in records])
    masks = region_masks(ring, corner)
    n_r, n_c = max(int(gr.max()), 5), max(int(gc.max()), 5)  # full grid even if a subset was evaluated
    vals = {m: np.array([r[m] for r in records]) for m in METRICS}

    # position means (5x5) -> used for between-position spread
    pos_mean = {m: np.full((n_r, n_c), np.nan) for m in METRICS}
    for i in range(1, n_r + 1):
        for j in range(1, n_c + 1):
            sel = (gr == i) & (gc == j)
            for m in METRICS:
                if sel.any():
                    pos_mean[m][i - 1, j - 1] = vals[m][sel].mean()
    pos_ring = np.maximum(np.abs(np.arange(1, n_r + 1)[:, None] - (n_r + 1) // 2),
                          np.abs(np.arange(1, n_c + 1)[None, :] - (n_c + 1) // 2))
    pos_corner = np.zeros_like(pos_ring, dtype=bool)
    pos_corner[[0, 0, -1, -1], [0, -1, 0, -1]] = True
    pos_masks = region_masks(pos_ring, pos_corner)

    # 1) region table: spread over crops (image content + position) and over position means
    region_rows = []
    for reg in REGIONS:
        sel = masks[reg]
        if not sel.any():
            print("Warning: no crops in region %s - skipped" % reg)
            continue
        for m in METRICS:
            v = vals[m][sel]
            pm = pos_mean[m][pos_masks[reg]]
            pm = pm[~np.isnan(pm)]
            region_rows.append({
                "model": args.label, "region": reg, "metric": m,
                "n_crops": int(sel.sum()), "n_positions": int(pos_masks[reg].sum()),
                "mean": float(v.mean()), "median": float(np.median(v)),
                "std_crops": float(v.std(ddof=1)) if v.size > 1 else 0.0,
                "std_positions": float(pm.std(ddof=1)) if pm.size > 1 else 0.0,
                "worst_position_mean": float(pm.min() if m != "mse" else pm.max()),
            })
    write_csv(os.path.join(args.out_dir, "region_summary.csv"), region_rows)

    # 2) paired center-vs-ring deltas: each source image is seen at every position,
    #    so delta_i = metric(center, img i) - mean_over_ring(metric(pos, img i))
    src = np.array([r["SourceFilename"] for r in records])
    pos_id = (gr - 1) * n_c + (gc - 1)
    uniq = np.unique(src)
    src_idx = {s: k for k, s in enumerate(uniq)}
    flat_masks = {reg: pos_masks[reg].ravel() for reg in REGIONS}
    deltas = {}
    for m in MAIN_METRICS + ["ssim", "psnr_gain"]:
        table = np.full((len(uniq), n_r * n_c), np.nan)
        table[[src_idx[s] for s in src], pos_id] = vals[m]
        complete = ~np.isnan(table).any(axis=1)
        t = table[complete]
        deltas[m] = {"n_source_images": int(complete.sum()),
                     "n_incomplete_dropped": int((~complete).sum())}
        if len(t) < 2:
            print("Warning: fewer than 2 source images seen at all positions - paired deltas skipped")
            continue
        center = t[:, flat_masks["center"]].mean(axis=1)
        for reg in ["inner8", "outer16", "corners4", "edges12"]:
            d = center - t[:, flat_masks[reg]].mean(axis=1)
            boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(args.n_boot)])
            deltas[m]["center_minus_" + reg] = {
                "mean": float(d.mean()), "median": float(np.median(d)), "std": float(d.std(ddof=1)),
                "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            }

    # 3) uniformity across the 25 position means
    uniformity = {}
    for m in MAIN_METRICS + ["ssim", "psnr_gain"]:
        g = pos_mean[m]
        if np.isnan(g).all():
            continue
        worst = np.unravel_index(np.nanargmin(g), g.shape)
        best = np.unravel_index(np.nanargmax(g), g.shape)
        uniformity[m] = {"std_across_positions": float(np.nanstd(g, ddof=1)),
                         "range": float(np.nanmax(g) - np.nanmin(g)),
                         "worst_position_rowcol": [int(worst[0] + 1), int(worst[1] + 1)],
                         "best_position_rowcol": [int(best[0] + 1), int(best[1] + 1)]}

    # grids
    for m in METRICS:
        with open(os.path.join(args.out_dir, "grid_%s.csv" % m), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["row\\col"] + list(range(1, n_c + 1)))
            for i in range(n_r):
                w.writerow([i + 1] + ["%.5f" % x for x in pos_mean[m][i]])
    plot_heatmaps(pos_mean, args)

    summary = {"model": args.label, "split": getattr(args, "split", None),
               "depth_um": getattr(args, "depth", None), "border_px": getattr(args, "border", None),
               "n_crops": len(records), "regions": region_rows, "paired_deltas": deltas,
               "uniformity": uniformity, "runtime": runtime}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    txt = format_summary(summary)
    with open(os.path.join(args.out_dir, "summary.txt"), "w") as f:
        f.write(txt)
    print(txt)
    return summary


def plot_heatmaps(pos_mean, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("psnr", "PSNR (dB)", "%.2f"), ("msssim", "MS-SSIM", "%.4f"),
              ("psnr_gain", "PSNR gain over input (dB)", "%.2f")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (m, title, fmt) in zip(axes, panels):
        g = pos_mean[m]
        im = ax.imshow(g, cmap="viridis")
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                ax.text(j, i, fmt % g[i, j], ha="center", va="center", fontsize=8,
                        color="white" if g[i, j] < np.nanmean(g) else "black")
        ax.set_title(title)
        ax.set_xticks(range(g.shape[1]))
        ax.set_xticklabels(range(1, g.shape[1] + 1))
        ax.set_yticks(range(g.shape[0]))
        ax.set_yticklabels(range(1, g.shape[0] + 1))
        ax.set_xlabel("GridColumn")
        ax.set_ylabel("GridRow")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("%s - position means" % args.label)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "heatmaps.png"), dpi=150)
    plt.close(fig)


def format_summary(s):
    L = ["Model: %s | split: %s | depth: %s um | border: %s px | crops: %d"
         % (s["model"], s["split"], s["depth_um"], s["border_px"], s["n_crops"]), ""]
    L.append("%-9s %-9s %7s %9s %9s %10s %10s %11s" % ("region", "metric", "n", "mean", "median",
                                                    "std_crops", "std_pos", "worst_pos"))
    for r in s["regions"]:
        if r["metric"] in ["psnr", "msssim", "psnr_in", "psnr_gain"]:
            L.append("%-9s %-9s %7d %9.4f %9.4f %10.4f %10.4f %11.4f"
                     % (r["region"], r["metric"], r["n_crops"], r["mean"], r["median"],
                        r["std_crops"], r["std_positions"], r["worst_position_mean"]))
    L += ["", "Paired deltas (center minus ring), per source image; mean [95% bootstrap CI], median:"]
    for m, d in s["paired_deltas"].items():
        L.append("  %s (n=%d images, %d incomplete dropped)" % (m, d["n_source_images"],
                                                               d["n_incomplete_dropped"]))
        for k, v in d.items():
            if k.startswith("center_minus_"):
                L.append("    %-22s %8.4f [%8.4f, %8.4f]  median %8.4f"
                         % (k, v["mean"], v["ci95"][0], v["ci95"][1], v["median"]))
    L += ["", "Uniformity across the 25 position means:"]
    for m, u in s["uniformity"].items():
        L.append("  %-9s std %.4f  range %.4f  worst %s  best %s"
                 % (m, u["std_across_positions"], u["range"], u["worst_position_rowcol"],
                    u["best_position_rowcol"]))
    if s.get("runtime"):
        rt = s["runtime"]
        L += ["", "Runtime %dx%d: median %.1f ms (p10 %.1f, p90 %.1f), peak %.2f GiB, %.2fM params"
              % (rt["input_size"], rt["input_size"], 1e3 * rt["median_s"], 1e3 * rt["p10_s"],
                 1e3 * rt["p90_s"], rt["peak_mem_GiB"], rt.get("n_params", 0) / 1e6)]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- main

def main():
    args = get_args()
    if args.out_dir is None:
        args.out_dir = os.path.join(HERE, "eval_results", args.label)
    os.makedirs(args.out_dir, exist_ok=True)
    print("Results will be saved to: %s" % os.path.abspath(args.out_dir))
    if args.summarize_only:
        summarize(read_per_crop(args.summarize_only), args)
        return
    rows = read_metadata(args.metadata, args.split, args.depth)
    if args.limit:
        keep = []
        for r in rows:
            if r["SourceFilename"] not in keep:
                keep.append(r["SourceFilename"])
            if len(keep) == args.limit:
                break
        keep = set(keep)
        rows = [r for r in rows if r["SourceFilename"] in keep]
    print("%d crops (split=%s, depth=%g um)" % (len(rows), args.split, args.depth))
    records, runtime = run_eval(args, rows)
    write_csv(os.path.join(args.out_dir, "per_crop.csv"), records)
    summarize(records, args, runtime)


if __name__ == "__main__":
    main()
