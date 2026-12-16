"""
plot_overall.py - side-by-side comparison of several models against B0 (same images, paired per image).

Inputs are the per_crop_wide.csv files from eval_strategy1.py that contain every model's columns
(e.g. eval_results/final_infocus and eval_results/final_depth/d*).

Figures (in --out_dir):
    overall_heatmaps.png  PSNR difference vs B0 per grid position at 0 µm (in-focus set, all 25
                          positions), one panel per model, one shared zero-centred colour scale.
                          Values are printed in every cell; dashed boxes = held-out positions.
    overall_depth.png     (a) mean PSNR and (b) mean MS-SSIM vs depth for B0 and every model;
                          (c) PSNR difference vs B0 at seen positions and (d) at held-out positions,
                          paired per source image, bands = 95% bootstrap CI.
    overall_heatmaps_msssim.png  the same for MS-SSIM (colours clipped at ±0.02, --clip_msssim).
Tables: overall_heatmaps.csv, overall_heatmaps_msssim.csv, overall_summary_msssim.csv, overall_depth.csv, overall_summary.csv (0 µm regions, with CIs).

Results from separate evaluation runs can be combined: give several --infocus files and several --depths
globs; they are joined crop by crop on the file name (shared columns such as B0 are taken from the first).

Line styles: at most 3 colours (more cannot be told apart reliably). Two checkpoints of the same model
can share a colour with --same_colour A:B, which draws A dashed with hollow markers in B's colour.

Usage (from ELEC576_project/finetune):
    python ELEC576/plot_overall.py \
        --models "M1_INFOCUS_JIT_e94=M1 in-focus (e94)" "M2_e100=M2 PSF-conditioned (e100)" "M1_MIX50_JIT_e44=M1 50% depth mix (e44)" \
        --infocus ELEC576/eval_results/final_infocus/per_crop_wide.csv \
        --depths "ELEC576/eval_results/final_depth/d*/per_crop_wide.csv" \
        --out_dir ELEC576/eval_results/comparison_overall
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from plot_comparison import grid, paired

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = ["#257de0", "#f47230", "#00b894"]     # fixed order: model 1, 2, 3 (validated all-pairs)
MARKERS = ["o", "^", "s"]
KEYS = ["SourceFilename", "Filename", "GridRow", "GridColumn", "Heldout", "Depth_um"]
REF_COLOR = "#6b6b6b"


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help='LABEL or "LABEL=Display name", in plotting order')
    ap.add_argument("--ref", default="B0")
    ap.add_argument("--infocus", nargs="+", required=True, help="per_crop_wide.csv file(s) from val_infocus")
    ap.add_argument("--depths", nargs="*", default=[], help="glob(s) of per_crop_wide.csv files from val_depths")
    ap.add_argument("--same_colour", nargs="*", default=[], help="A:B draws model A dashed in model B's colour")
    ap.add_argument("--out_dir", default=os.path.join(HERE, "eval_results", "comparison_overall"))
    ap.add_argument("--clip", type=float, default=2.0, help="Colour-scale limit (dB) for the PSNR heatmaps; "
                                                             "larger values still printed in the cell")
    ap.add_argument("--clip_msssim", type=float, default=0.02, help="Colour-scale limit for the MS-SSIM heatmaps")
    ap.add_argument("--heatmaps_only", action="store_true", help="Skip the depth figure")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def check_cols(df, labels, src):
    miss = [l for l in labels if "psnr_" + l not in df]
    if miss:
        have = [c[5:] for c in df.columns if c.startswith("psnr_") and c != "psnr_in"]
        raise SystemExit("%s lacks %s (it has %s)" % (src, miss, have))


def styles(models, same):
    """Colour/marker/line style per model label."""
    pair = dict(x.split(":", 1) for x in same)
    main = [l for l, _ in models if l not in pair]
    if len(main) > len(COLORS):
        raise SystemExit("At most %d colours per figure; use --same_colour for checkpoints of one model" % len(COLORS))
    st = {l: dict(color=COLORS[i], marker=MARKERS[i], ls="-", mfc=COLORS[i]) for i, l in enumerate(main)}
    for x, y in pair.items():
        if y not in st:
            raise SystemExit("--same_colour %s:%s - %s is not a plotted model" % (x, y, y))
        st[x] = dict(st[y], ls="--", mfc="white")
    return st


def load(patterns):
    """Concatenate the files of each pattern, then join the patterns crop by crop."""
    out = None
    for p in patterns:
        files = sorted(glob.glob(p))
        if not files:
            raise SystemExit("No files match %s" % p)
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        if out is None:
            out = df
            continue
        new = [c for c in df.columns if c not in out.columns]
        n = len(out)
        out = out.merge(df[KEYS + new], on=KEYS, how="inner", validate="one_to_one")
        if len(out) != n:
            raise SystemExit("%s does not cover the same crops (%d vs %d rows)" % (p, len(out), n))
    return out


METRICS = {   # key: (name, unit, cell format, default colour limit, file suffix)
    "psnr": ("PSNR", " dB", "%+.2f", 2.0, ""),
    "msssim": ("MS-SSIM", "", "%+.3f", 0.02, "_msssim"),
}


def heatmaps(inf, models, a, rng, plt, metric="psnr"):
    from matplotlib.patches import Rectangle
    mname, unit, fmt, lim_default, suffix = METRICS[metric]
    lim = (a.clip if metric == "psnr" else a.clip_msssim) or lim_default
    held = inf[inf.Heldout == 1][["GridRow", "GridColumn"]].drop_duplicates().values
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(4.3 * n + 0.8, 4.9), squeeze=False)
    axes = axes[0]
    g0 = grid(inf, "%s_%s" % (metric, a.ref))
    rows, summ = [], []
    regions = {"corner (1,1)": (inf.GridRow == 1) & (inf.GridColumn == 1),
               "4 corners": inf.GridRow.isin([1, 5]) & inf.GridColumn.isin([1, 5]),
               "seen 20": inf.Heldout == 0, "held-out 5": inf.Heldout == 1, "all 25": inf.Heldout >= 0}
    for k, (lab, name) in enumerate(models):
        d = grid(inf, "%s_%s" % (metric, lab)) - g0
        ax = axes[k]
        im = ax.imshow(d, cmap="RdBu", vmin=-lim, vmax=lim)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, fmt % d[i, j], ha="center", va="center", fontsize=8 if metric == "psnr" else 7.5,
                        color="white" if abs(d[i, j]) > 0.62 * lim else "black")
                rows.append({"model": lab, "row": i + 1, "col": j + 1, "B0_" + metric: g0[i, j],
                             "model_" + metric: g0[i, j] + d[i, j], "d" + metric: d[i, j],
                             "heldout": int(any((held == [i + 1, j + 1]).all(1)))})
        for r, c in held:
            ax.add_patch(Rectangle((c - 1.5, r - 1.5), 1, 1, fill=False, ec="k", lw=1.4, ls="--"))
        stats = {}
        for reg, mk in regions.items():
            m, lo, hi, nimg = paired(inf[mk], lab, a.ref, metric, a.n_boot, rng)
            stats[reg] = m
            summ.append({"model": lab, "region": reg, "d" + metric: m, "ci_lo": lo, "ci_hi": hi, "n_images": nimg,
                         "psnr_B0": inf.loc[mk, "psnr_" + a.ref].mean(), "psnr_model": inf.loc[mk, "psnr_" + lab].mean(),
                         "msssim_B0": inf.loc[mk, "msssim_" + a.ref].mean(),
                         "msssim_model": inf.loc[mk, "msssim_" + lab].mean()})
        ax.set_title(("%s\n(1,1) " + fmt + "  ·  seen " + fmt + "  ·  held-out " + fmt + unit)
                     % (name, stats["corner (1,1)"], stats["seen 20"], stats["held-out 5"]), fontsize=9.5)
        ax.set_xticks(range(5))
        ax.set_xticklabels(range(1, 6), fontsize=8)
        ax.set_yticks(range(5))
        ax.set_yticklabels(range(1, 6), fontsize=8)
        ax.set_xlabel("grid column", fontsize=8)
        if k == 0:
            ax.set_ylabel("grid row", fontsize=8)
    fig.subplots_adjust(left=0.05, right=0.9, top=0.8, bottom=0.11, wspace=0.18)
    cax = fig.add_axes([0.915, 0.15, 0.012, 0.6])
    cb = fig.colorbar(im, cax=cax, extend="both")
    cb.set_label("%s minus %s%s" % (mname, a.ref, " (dB)" if unit else ""), fontsize=8.5)
    fig.suptitle("%s difference vs %s at 0 µm (in-focus validation set, %d images per position). "
                 "Colours clipped at ±%g%s; cells show the actual value. Dashed = held-out positions."
                 % (mname, a.ref, inf.SourceFilename.nunique(), lim, unit), fontsize=9.5)
    fig.savefig(os.path.join(a.out_dir, "overall_heatmaps%s.png" % suffix), dpi=160)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(a.out_dir, "overall_heatmaps%s.csv" % suffix), index=False)
    pd.DataFrame(summ).to_csv(os.path.join(a.out_dir, "overall_summary%s.csv" % suffix), index=False)
    return pd.DataFrame(summ)


def depth_figure(dep, models, a, rng, plt, st):
    out = []
    for dz, sub in dep.groupby("Depth_um"):
        r = {"depth_um": dz, "n_images": sub.SourceFilename.nunique(), "n_crops": len(sub),
             "psnr_" + a.ref: sub["psnr_" + a.ref].mean(), "msssim_" + a.ref: sub["msssim_" + a.ref].mean()}
        for lab, _ in models:
            r["psnr_" + lab] = sub["psnr_" + lab].mean()
            r["msssim_" + lab] = sub["msssim_" + lab].mean()
            for reg, mk in [("seen", sub.Heldout.values == 0), ("heldout", sub.Heldout.values == 1)]:
                m, lo, hi, _ = paired(sub[mk], lab, a.ref, "psnr", a.n_boot, rng)
                r.update({"d_%s_%s" % (reg, lab): m, "d_%s_%s_lo" % (reg, lab): lo, "d_%s_%s_hi" % (reg, lab): hi})
        out.append(r)
    t = pd.DataFrame(out).sort_values("depth_um")
    t.to_csv(os.path.join(a.out_dir, "overall_depth.csv"), index=False)

    x = t.depth_um.values
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    ax = ax.ravel()
    for k, (m, lab_y) in enumerate([("psnr", "Mean PSNR (dB)"), ("msssim", "Mean MS-SSIM")]):
        ax[k].plot(x, t["%s_%s" % (m, a.ref)], "--", color=REF_COLOR, lw=2, marker="o", ms=5, mfc="white",
                   label=a.ref)
        for lab, name in models:
            s_ = st[lab]
            ax[k].plot(x, t["%s_%s" % (m, lab)], ls=s_["ls"], color=s_["color"], lw=2, marker=s_["marker"], ms=6,
                       mfc=s_["mfc"], label=name)
        ax[k].set_ylabel(lab_y)
        ax[k].set_title("(%s) %s, all positions in the multi-depth set" % ("ab"[k], lab_y.replace("Mean ", "mean ")),
                        fontsize=10)
    for k, (reg, txt) in enumerate([("seen", "seen positions"), ("heldout", "held-out positions")]):
        axk = ax[2 + k]
        for lab, name in models:
            s_ = st[lab]
            y = t["d_%s_%s" % (reg, lab)].values
            if s_["ls"] == "-":     # CI bands for the solid lines only, to keep the panel readable
                axk.fill_between(x, t["d_%s_%s_lo" % (reg, lab)], t["d_%s_%s_hi" % (reg, lab)],
                                 color=s_["color"], alpha=0.14, lw=0)
            axk.plot(x, y, ls=s_["ls"], color=s_["color"], lw=2, marker=s_["marker"], ms=6, mfc=s_["mfc"], label=name)
        axk.axhline(0, color="k", lw=0.9)
        axk.set_ylabel("PSNR minus %s (dB)" % a.ref)
        axk.set_title("(%s) PSNR difference vs %s, %s (bands = 95%% CI)" % ("cd"[k], a.ref, txt), fontsize=10)
    lo = min(ax[2].get_ylim()[0], ax[3].get_ylim()[0])
    hi = max(ax[2].get_ylim()[1], ax[3].get_ylim()[1])
    for axk in ax[2:]:
        axk.set_ylim(lo, hi)
    for axk in ax:
        axk.set_xlabel("depth (µm)")
        axk.set_xticks(x)
        axk.grid(alpha=0.3)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, 0.985))
    nimg = sorted(set(t.n_images))
    fig.suptitle("Multi-depth validation set (no corners (1,1), (1,5), (5,1); %s images per depth). "
                 "Differences are paired per source image." % ", ".join(map(str, nimg)), fontsize=9.5, y=0.945)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(a.out_dir, "overall_depth.png"), dpi=160)
    plt.close(fig)
    return t


def main():
    a = get_args()
    os.makedirs(a.out_dir, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = [tuple(m.split("=", 1)) if "=" in m else (m, m) for m in a.models]
    st = styles(models, a.same_colour)
    labels = [l for l, _ in models] + [a.ref]
    rng = np.random.default_rng(a.seed)

    inf = load(a.infocus)
    check_cols(inf, labels, a.infocus)
    pd.set_option("display.width", 200)
    for metric in ("psnr", "msssim"):
        s = heatmaps(inf, models, a, rng, plt, metric)
        print(s.round(4).to_string(index=False))

    if a.depths and not a.heatmaps_only:
        dep = load(a.depths)
        check_cols(dep, labels, "depth files")
        t = depth_figure(dep, models, a, rng, plt, st)
        cols = ["depth_um", "n_images"] + ["d_%s_%s" % (r, l) for l, _ in models for r in ("seen", "heldout")]
        print(t[cols].round(3).to_string(index=False))
    print("saved to %s" % a.out_dir)


if __name__ == "__main__":
    main()
