"""
plot_comparison.py - report figures for one model against a reference (default B0), from the
per_crop_wide.csv files written by eval_strategy1.py. No GPU needed.

Figures (in --out_dir):
    heatmaps_<model>.png   5x5 grids at 0 um: PSNR and MS-SSIM for the reference and the model on ONE
                           shared scale per metric, plus model - reference on a zero-centred scale.
                           Dashed boxes = held-out positions.
    depth_<model>.png      mean PSNR and MS-SSIM vs depth for both models, and the paired PSNR
                           difference (model - reference) per depth with 95% bootstrap CIs, for all
                           positions, seen positions and held-out positions.
Tables: grids_<model>.csv, depth_<model>.csv

Usage (from ELEC576_project/finetune):
    python ELEC576/plot_comparison.py --model M1_INFOCUS_JIT_e94 \
        --infocus ELEC576/eval_results/sweep_infocusonly_infocus/per_crop_wide.csv \
        --depths "ELEC576/eval_results/final_depth_m1e94/d*/per_crop_wide.csv" \
        --label "M1 (in-focus only, epoch 94)" --out_dir ELEC576/eval_results/comparison_m1e94
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Model label as in the CSV columns, e.g. M1_INFOCUS_JIT_e94")
    ap.add_argument("--ref", default="B0")
    ap.add_argument("--label", default=None, help="Display name for the model")
    ap.add_argument("--infocus", required=True, help="per_crop_wide.csv from val_infocus")
    ap.add_argument("--depths", nargs="*", default=[], help="per_crop_wide.csv file(s) or glob(s) from val_depths")
    ap.add_argument("--out_dir", default=os.path.join(HERE, "eval_results", "comparison"))
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def grid(df, col):
    g = np.full((5, 5), np.nan)
    for (r, c), v in df.groupby(["GridRow", "GridColumn"])[col].mean().items():
        g[r - 1, c - 1] = v
    return g


def paired(df, a, b, metric, n_boot, rng):
    d = (df["%s_%s" % (metric, a)] - df["%s_%s" % (metric, b)]).groupby(df.SourceFilename).mean().values
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), len(d)


def heatmaps(inf, a, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from matplotlib.patches import Rectangle

    held = inf[inf.Heldout == 1][["GridRow", "GridColumn"]].drop_duplicates().values
    name = a.label or a.model
    rows = [("psnr", "PSNR (dB)", "%.2f", "%+.2f"), ("msssim", "MS-SSIM", "%.3f", "%+.3f")]
    fig = plt.figure(figsize=(15, 8.6))
    gs = gridspec.GridSpec(2, 6, width_ratios=[1, 1, 0.05, 0.32, 1, 0.05], wspace=0.25, hspace=0.32)
    tables = []
    for ri, (m, mlabel, fmt, dfmt) in enumerate(rows):
        g_ref, g_mod = grid(inf, "%s_%s" % (m, a.ref)), grid(inf, "%s_%s" % (m, a.model))
        g_d = g_mod - g_ref
        allv = np.concatenate([g_ref.ravel(), g_mod.ravel()])
        lo, hi = np.nanpercentile(allv, 5), np.nanmax(allv)
        dl = np.nanmax(np.abs(g_d))
        for ci, (title, g, cmap, vmin, vmax, f) in enumerate([
                ("%s: %s" % (a.ref, mlabel), g_ref, "viridis", lo, hi, fmt),
                ("%s: %s" % (name, mlabel), g_mod, "viridis", lo, hi, fmt),
                ("%s minus %s: %s" % (name, a.ref, mlabel), g_d, "RdBu", -dl, dl, dfmt)]):
            ax = fig.add_subplot(gs[ri, [0, 1, 4][ci]])
            im = ax.imshow(g, cmap=cmap, vmin=vmin, vmax=vmax)
            for i in range(5):
                for j in range(5):
                    t = (g[i, j] - vmin) / (vmax - vmin)
                    dark = t < 0.45 if cmap == "viridis" else abs(t - 0.5) > 0.32
                    ax.text(j, i, f % g[i, j], ha="center", va="center", fontsize=7.5,
                            color="white" if dark else "black")
            for r, c in held:
                ax.add_patch(Rectangle((c - 1.5, r - 1.5), 1, 1, fill=False, ec="k", lw=1.4, ls="--"))
            ax.set_title(title, fontsize=9.5)
            ax.set_xticks(range(5))
            ax.set_xticklabels(range(1, 6), fontsize=8)
            ax.set_yticks(range(5))
            ax.set_yticklabels(range(1, 6), fontsize=8)
            ax.set_xlabel("grid column", fontsize=8)
            ax.set_ylabel("grid row", fontsize=8)
            if ci == 1:
                cb = fig.colorbar(im, cax=fig.add_subplot(gs[ri, 2]), extend="min")
                cb.set_label(mlabel + ", shared scale", fontsize=8)
            if ci == 2:
                cb = fig.colorbar(im, cax=fig.add_subplot(gs[ri, 5]))
                cb.set_label("difference, zero-centred", fontsize=8)
        for i in range(5):
            for j in range(5):
                tables.append({"metric": m, "row": i + 1, "col": j + 1, a.ref: g_ref[i, j], a.model: g_mod[i, j],
                               "diff": g_d[i, j], "heldout": int(any((held == [i + 1, j + 1]).all(1)))})
    fig.suptitle("0 µm validation (243 images per position). Dashed boxes = held-out positions; "
                 "colourbar arrows mark values below the shared range.", fontsize=9.5)
    fig.savefig(os.path.join(out_dir, "heatmaps_%s.png" % a.model), dpi=160, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(tables).to_csv(os.path.join(out_dir, "grids_%s.csv" % a.model), index=False)


def depth_figure(inf, dep, a, out_dir, rng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    name = a.label or a.model
    rows = []
    for d, sub in dep.groupby("Depth_um"):
        rows.append(("val_depths", d, sub))
    if 0 not in set(dep.Depth_um):
        rows.append(("val_infocus", 0, inf))      # 0 um point from the in-focus set if the depth files lack it
    out = []
    for src, d, sub in rows:
        r = {"depth_um": d, "source": src, "n_images": sub.SourceFilename.nunique(), "n_crops": len(sub)}
        for mdl in (a.ref, a.model):
            r["psnr_" + mdl] = sub["psnr_" + mdl].mean()
            r["msssim_" + mdl] = sub["msssim_" + mdl].mean()
        if src == "val_infocus":
            # absolute means restricted to the positions the multi-depth set has, so the 0 um point
            # is comparable with the curve (the depth set lacks corners (1,1), (1,5), (5,1))
            pos = set(zip(dep.GridRow, dep.GridColumn))
            mt = sub[[(r_, c_) in pos for r_, c_ in zip(sub.GridRow, sub.GridColumn)]]
            r["n_positions_matched"] = len(pos)
            for mdl in (a.ref, a.model):
                r["psnr_matched_" + mdl] = mt["psnr_" + mdl].mean()
                r["msssim_matched_" + mdl] = mt["msssim_" + mdl].mean()
        for reg, mk in [("all", np.ones(len(sub), bool)), ("seen", sub.Heldout.values == 0),
                        ("heldout", sub.Heldout.values == 1)]:
            if mk.any():
                m, lo, hi, n = paired(sub[mk], a.model, a.ref, "psnr", a.n_boot, rng)
                r.update({"dpsnr_%s" % reg: m, "dpsnr_%s_lo" % reg: lo, "dpsnr_%s_hi" % reg: hi})
        out.append(r)
    t = pd.DataFrame(out).sort_values("depth_um")
    t.to_csv(os.path.join(out_dir, "depth_%s.csv" % a.model), index=False)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    dv = t.depth_um.values
    z = t.source.values == "val_infocus"
    for k, (m, lab) in enumerate([("psnr", "Mean PSNR (dB)"), ("msssim", "Mean MS-SSIM")]):
        for mdl, col, txt in [(a.ref, "#5F5E5A", a.ref), (a.model, "#185FA5", name)]:
            # absolute values only from the multi-depth set: the in-focus set has different crops
            ax[k].plot(dv[~z], t["%s_%s" % (m, mdl)].values[~z], "-o", color=col, ms=4, label=txt)
            if z.any():   # 0 um from the in-focus set, same positions as the curve, own marker
                ax[k].plot(dv[z], t["%s_matched_%s" % (m, mdl)].values[z], "D", mfc="white", mec=col,
                           ms=7, mew=1.5, label=("%s, 0 \u00b5m*" % (a.ref if mdl == a.ref else a.model.split("_")[0])))
        ax[k].set_ylabel(lab)
        ax[k].set_title(lab.replace("Mean ", "") + " averaged over all positions present", fontsize=9.5)
    for reg, col, lab in [("all", "#185FA5", "all positions"), ("seen", "#1D9E75", "seen positions"),
                          ("heldout", "#D85A30", "held-out positions")]:
        if "dpsnr_" + reg not in t:
            continue
        ax[2].plot(dv[~z], t["dpsnr_" + reg].values[~z], "-o", color=col, ms=4, label=lab)
        ax[2].fill_between(dv[~z], t["dpsnr_%s_lo" % reg].values[~z], t["dpsnr_%s_hi" % reg].values[~z],
                           color=col, alpha=0.15)
        if z.any():   # 0 um from the in-focus set: its own marker with CI, not joined to the curve
            ax[2].errorbar(dv[z], t["dpsnr_" + reg].values[z],
                           yerr=[t["dpsnr_" + reg].values[z] - t["dpsnr_%s_lo" % reg].values[z],
                                 t["dpsnr_%s_hi" % reg].values[z] - t["dpsnr_" + reg].values[z]],
                           fmt="D", mfc="white", mec=col, ecolor=col, ms=7, capsize=3)
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set_ylabel("PSNR difference vs %s (dB)" % a.ref)
    ax[2].set_title("%s minus %s, paired per image (bands = 95%% CI)" % (name, a.ref), fontsize=9.5)
    for x in ax:
        x.set_xlabel("depth (µm)")
        x.set_xticks(sorted(set(dv)))
        x.grid(alpha=0.3)
        x.legend(fontsize=8)
    note = ("Depths \u2260 0 from the multi-depth validation set (no corners (1,1), (1,5), (5,1)); the 0 \u00b5m "
            "points (diamonds) come from the in-focus set, so they are not joined to the curves: in the left two panels "
            "they average the same positions as the curves; in the right panel they cover all 25 positions. " if z.any() else
            "All depths from the multi-depth validation set, which lacks corners (1,1), (1,5), (5,1). ")
    note += "Images per depth: %s." % ", ".join("%d" % n for n in sorted(set(t.n_images)))
    if z.any():
        note += (" *The in-focus set uses different source images from the multi-depth set, so its absolute "
                 "PSNR/MS-SSIM sit at a different level; compare the two models at 0 \u00b5m with each other, "
                 "not with the curve.")
    import textwrap
    fig.suptitle("\n".join(textwrap.wrap(note, 210)), fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out_dir, "depth_%s.png" % a.model), dpi=160)
    plt.close(fig)
    return t


def main():
    a = get_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    inf = pd.read_csv(a.infocus)
    for m in (a.ref, a.model):
        if "psnr_" + m not in inf:
            raise SystemExit("Column psnr_%s not in %s" % (m, a.infocus))
    heatmaps(inf, a, a.out_dir)
    files = sorted({f for p in a.depths for f in glob.glob(p)})
    if files:
        dep = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        t = depth_figure(inf, dep, a, a.out_dir, rng)
        print(t.round(3).to_string(index=False))
    print("saved to %s" % a.out_dir)


if __name__ == "__main__":
    main()
