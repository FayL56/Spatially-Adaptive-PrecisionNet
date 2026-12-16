"""
frontier.py - gain-vs-retention trade-off plots from checkpoint sweeps (no GPU needed).

Reads the per_crop_wide.csv files written by eval_strategy1.py --all_checkpoints:
    --infocus   sweep on val_infocus.csv (0 um, all 25 positions)
    --depths    sweep on val_depths.csv restricted to the other depths (Depth_um != 0)
and computes, for every model, paired per-image PSNR differences against B0:

    gain axes (higher = better)      gain_11       corner (1,1) at 0 um
                                     gain_corners  the 4 corners at 0 um
                                     gain_seen     the 20 seen positions at 0 um
    retention axes (closer to 0 = less forgetting)
                                     ret_heldout   the 5 held-out positions at 0 um
                                     ret_depths    all positions at the other depths
                                     ret_depths_heldout  held-out positions at the other depths

Each run becomes a trajectory through its checkpoints (epoch order). Points that no other point of
the same run beats on both axes are drawn filled (that run's frontier); the others are hollow.

Outputs in --out_dir: frontier_points.csv, frontier_<gain>_vs_<retention>.png for the main pairs.

Usage (from ELEC576_project/finetune):
    python ELEC576/frontier.py --infocus ELEC576/eval_results/sweep_infocus --depths ELEC576/eval_results/sweep_depths
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
GAINS = {"gain_11": "Gain at corner (1,1), 0 um (dB)", "gain_corners": "Gain at the 4 corners, 0 um (dB)",
         "gain_seen": "Gain at the 20 seen positions, 0 um (dB)"}
RETS = {"ret_depths": "Change at the other depths, all positions (dB)",
        "ret_heldout": "Change at held-out positions, 0 um (dB)",
        "ret_depths_heldout": "Change at held-out positions, other depths (dB)"}
PLOTS = [("gain_11", "ret_depths"), ("gain_11", "ret_heldout"), ("gain_corners", "ret_depths"),
         ("gain_corners", "ret_heldout")]


def paired_vs_b0(df, label, mask):
    sub = df[mask]
    if not len(sub):
        return np.nan
    return float((sub["psnr_" + label] - sub["psnr_B0"]).groupby(sub.SourceFilename).mean().mean())


def models_in(df):
    return [c[5:] for c in df.columns if c.startswith("psnr_") and c not in ("psnr_in", "psnr_B0")]


def parse(label):
    """'M1_e44' -> ('M1', 44); 'M1_best' -> ('M1', 'best'); 'M1jit_e9' -> ('M1jit', 9)."""
    m = re.match(r"^(.*)_e(\d+)$", label)
    if m:
        return m.group(1), int(m.group(2))
    m = re.match(r"^(.*)_(best|final)$", label)
    return (m.group(1), m.group(2)) if m else (label, None)


def pareto(x, y):
    """Indices not dominated (higher y and higher x are both better)."""
    keep = []
    for i in range(len(x)):
        dominated = any((x[j] >= x[i] and y[j] >= y[i]) and (x[j] > x[i] or y[j] > y[i]) for j in range(len(x)))
        keep.append(not dominated)
    return np.array(keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--infocus", required=True, help="eval_strategy1 output folder for val_infocus")
    ap.add_argument("--depths", default=None, help="eval_strategy1 output folder for the other depths")
    ap.add_argument("--out_dir", default=os.path.join(HERE, "eval_results", "frontier"))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    inf = pd.read_csv(os.path.join(a.infocus, "per_crop_wide.csv"))
    dep = pd.read_csv(os.path.join(a.depths, "per_crop_wide.csv")) if a.depths else None
    if dep is not None:
        dep = dep[dep.Depth_um != 0]
    c11 = ((inf.GridRow == 1) & (inf.GridColumn == 1)).values
    corners = inf[["GridRow", "GridColumn"]].apply(tuple, axis=1).isin([(1, 1), (1, 5), (5, 1), (5, 5)]).values
    rows = []
    for label in models_in(inf):
        run, ep = parse(label)
        r = {"model": label, "run": run, "epoch": ep,
             "gain_11": paired_vs_b0(inf, label, c11),
             "gain_corners": paired_vs_b0(inf, label, corners),
             "gain_seen": paired_vs_b0(inf, label, inf.Heldout.values == 0),
             "ret_heldout": paired_vs_b0(inf, label, inf.Heldout.values == 1)}
        if dep is not None and ("psnr_" + label) in dep:
            r["ret_depths"] = paired_vs_b0(dep, label, np.ones(len(dep), bool))
            r["ret_depths_heldout"] = paired_vs_b0(dep, label, dep.Heldout.values == 1)
        rows.append(r)
    pts = pd.DataFrame(rows)
    pts.to_csv(os.path.join(a.out_dir, "frontier_points.csv"), index=False)
    print(pts.round(3).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    palette = ["#185FA5", "#D85A30", "#1D9E75", "#7F77DD", "#BA7517", "#D4537E", "#5F5E5A"]
    runs = list(dict.fromkeys(pts.run))
    for gy, rx in PLOTS:
        if rx not in pts or pts[rx].isna().all():
            continue
        fig, ax = plt.subplots(figsize=(7.5, 5.6))
        for k, run in enumerate(runs):
            s = pts[pts.run == run].copy()
            col = palette[k % len(palette)]
            num = s[s.epoch.apply(lambda e: isinstance(e, (int, np.integer)))].sort_values("epoch")
            if len(num):
                ax.plot([0] + list(num[rx]), [0] + list(num[gy]), "-", color=col, lw=1.2, alpha=0.7,
                        label=run)                                   # every run starts at B0
                front = pareto(num[rx].values, num[gy].values)
                ax.scatter(num[rx][front], num[gy][front], color=col, s=36, zorder=3)
                ax.scatter(num[rx][~front], num[gy][~front], facecolors="none", edgecolors=col, s=36, zorder=3)
                for _, r in num.iterrows():
                    ax.annotate(str(r.epoch), (r[rx], r[gy]), textcoords="offset points", xytext=(4, 3),
                                fontsize=7, color=col)
            for _, r in s[~s.index.isin(num.index)].iterrows():
                ax.scatter(r[rx], r[gy], marker="*", s=110, color=col, edgecolors="k", zorder=4)
                ax.annotate(r.model, (r[rx], r[gy]), textcoords="offset points", xytext=(5, -9), fontsize=7)
        ax.scatter([0], [0], marker="X", s=80, color="k", zorder=4)
        ax.annotate("B0", (0, 0), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.axhline(0, color="gray", lw=0.6)
        ax.axvline(0, color="gray", lw=0.6)
        ax.set_xlabel(RETS[rx] + "  (right = less forgetting)")
        ax.set_ylabel(GAINS[gy])
        ax.set_title("Gain vs retention, paired per image vs B0. Numbers = epoch; filled = on that run's "
                     "frontier", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out_dir, "frontier_%s_vs_%s.png" % (gy, rx)), dpi=150)
        plt.close(fig)
    print("saved to %s" % a.out_dir)


if __name__ == "__main__":
    main()
