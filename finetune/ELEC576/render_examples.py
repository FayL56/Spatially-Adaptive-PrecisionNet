"""
render_examples.py - a grid of example reconstructions: one row per example crop, columns
Input | B0 | <models...> | Ground truth. Every panel is shown on the same 0-1 grey scale and labelled
with its PSNR / MS-SSIM against the ground truth (computed here, as in eval_strategy1.py).

Two versions of the figure are written from one run (the models only run once):
    <name>.png         technical labels: source file, grid position (row,col), held-out flag, depth
    <name>_poster.png  plain-language labels for a poster: sample type, where in the field of view,
                       how far out of focus; larger text; best PSNR per row in bold

Rows (--rows), in order; each item is one of
    FILENAME                 an exact crop file name from the manifests
    usaf:R,C:DEPTH           the USAF target at grid position (R,C) and DEPTH µm
    gain:Q                   crop at quantile Q of the PSNR gain of --feature over B0 (e.g. gain:0.95)
    median:D                 median-gain crop at ±D µm (e.g. median:100)
    spread[:Q]               crop with a large PSNR spread between the models shown (B0 + --models),
                             at quantile Q of the spread (default 0.99)
The gain/median/spread rows skip USAF images and near-empty crops (any model above 40 dB), whose dB
differences are dominated by tiny absolute errors, and use a high quantile rather than the extreme.
Presets (used when --rows is not given):
    mixed  usaf:1,1:0  usaf:3,1:-100  gain:0.95  median:100  gain:0.05
    usaf   the USAF target at (1,1) 0, (3,1) 0, (4,4) -100, (2,5) +100, (5,2) +200, (3,3) -200 µm

The USAF source is the USAF/target image with the most structure (highest ground-truth std at the
centre position) unless --usaf_source is given; usaf_candidates.png shows all of them.

Scores for gain/median/spread come from per_crop_wide.csv files (eval_strategy1.py): --infocus FILES
and --depths GLOBS, joined crop by crop as in plot_overall.py (so files from separate runs can be mixed).

Usage (from ELEC576_project/finetune), see --help for all options:
  python ELEC576/render_examples.py --rows usaf:1,1:0 usaf:3,1:-100 median:100 spread \
      --ckpt M1_MIX50_JIT_e44=ELEC576/runs/m1_mix50_jit/model_epoch_44.pt \
      --m2 M2_e216=ELEC576/M2_position_holdout_20train_5test/checkpoints/best_model.pt \
      --models "M2_e216=M2 PSF-conditioned" "M1_MIX50_JIT_e44=M1 50% depth mix" \
      --poster_names "M2: PSF-conditioned" "M1: position-conditioned" \
      --feature M1_MIX50_JIT_e44 --infocus A.csv B.csv --depths "A/d*/per_crop_wide.csv" "B/d*/per_crop_wide.csv"
"""
import argparse
import os
import textwrap

import numpy as np
import pandas as pd

import elec576_paths as P

USAF_KEYS = ("usaf", "target_")
PRESETS = {"mixed": ["usaf:1,1:0", "usaf:3,1:-100", "gain:0.95", "median:100", "gain:0.05"],
           "usaf": ["usaf:1,1:0", "usaf:3,1:0", "usaf:4,4:-100", "usaf:2,5:100", "usaf:5,2:200", "usaf:3,3:-200"]}
SAMPLE_TYPES = [   # (substring in the source file name, plain-language sample type), first match wins
    ("usaf", "Resolution test target"), ("target_", "Resolution test target"),
    ("lenstissue", "Lens tissue fibres"), ("bpae", "Cells (BPAE, fluorescent)"),
    ("mice", "Mouse brain tissue"), ("fish", "Zebrafish tissue"), ("actin", "Actin filaments"),
    ("colony", "Cell colony"), ("edge_c=", "Cell colony"), ("aics", "Cells"), ("nhp_", "Primate tissue"),
    ("vessel", "Blood vessels"), ("beads", "Fluorescent beads"), ("deepdof", "Tissue"),
    ("hydra", "Hydra"), ("convallaria", "Plant tissue (Convallaria)"), ("oralcells", "Oral cells"),
    ("cellsp", "Cells"),
]


def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="mixed")
    ap.add_argument("--rows", nargs="*", default=[], help="Row items (see above); overrides --preset")
    ap.add_argument("--models", nargs="+", required=True, help='Columns after B0: "LABEL=Display name"')
    ap.add_argument("--poster_names", nargs="*", default=[], help="Poster column names for --models, same order (| = line break)")
    ap.add_argument("--poster_labels", nargs="*", default=[],
                    help="Poster row labels, one per row (use | for a line break); default: generated")
    ap.add_argument("--ckpt", nargs="*", default=[], help="LABEL=path for B1/M1 checkpoints")
    ap.add_argument("--m2", nargs="*", default=[], help="LABEL=path for M2 checkpoints")
    ap.add_argument("--feature", default=None, help="Model whose gain vs B0 picks gain/median rows")
    ap.add_argument("--infocus", nargs="*", default=[], help="per_crop_wide.csv file(s), in-focus set")
    ap.add_argument("--depths", nargs="*", default=[], help="per_crop_wide.csv glob(s), multi-depth set")
    ap.add_argument("--usaf_source", default=None)
    ap.add_argument("--find", choices=["spread", "gain"], default=None,
                    help="Instead of a figure, write a contact sheet of candidate crops: those with a large "
                         "PSNR spread between models (or large gain of --feature) that also have the most "
                         "visible detail, so you can pick one by eye and pass its file name to --rows")
    ap.add_argument("--top", type=int, default=24, help="Number of candidates on the contact sheet")
    ap.add_argument("--min_q", type=float, default=0.9,
                    help="Candidates must be at or above this quantile of the spread/gain")
    ap.add_argument("--no_gt", action="store_true", help="Leave out the ground-truth column (scores still use it)")
    ap.add_argument("--manifest_infocus", default=os.path.join(P.MANIFESTS, "val_infocus.csv"))
    ap.add_argument("--manifest_depths", default=os.path.join(P.MANIFESTS, "val_depths.csv"))
    ap.add_argument("--roots", default=os.path.join(P.MANIFESTS, "data_roots.json"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--out_dir", default=os.path.join(P.HERE, "eval_results", "examples"))
    ap.add_argument("--name", default=None, help="Output file stem (default examples_<preset> or examples_custom)")
    return ap.parse_args()


def is_usaf(name):
    return any(k in name.lower() for k in USAF_KEYS)


def sample_type(source):
    s = source.lower()
    return next((t for k, t in SAMPLE_TYPES if k in s), "Microscopy image")


def manifests(a):
    inf = pd.read_csv(a.manifest_infocus).assign(vset="in-focus")
    dep = pd.read_csv(a.manifest_depths).assign(vset="multi-depth")
    return pd.concat([inf, dep], ignore_index=True)


def one(man, source, r, c, depth):
    vset = "in-focus" if depth == 0 else "multi-depth"     # 0 µm from the in-focus set (all 25 positions)
    m = man[(man.SourceFilename == source) & (man.GridRow == r) & (man.GridColumn == c)
            & (man.Depth_um == depth) & (man.vset == vset)]
    if len(m) != 1:
        raise SystemExit("No crop for %s at (%d,%d), %+d µm in the %s set" % (source, r, c, depth, vset))
    return m.iloc[0].Filename


def pick_usaf_source(man, a, ds_cls):
    import matplotlib.pyplot as plt
    cands = sorted(s for s in man.SourceFilename.unique() if is_usaf(s))
    rows = man[(man.vset == "in-focus") & (man.GridRow == 3) & (man.GridColumn == 3)
               & man.SourceFilename.isin(cands)].sort_values("SourceFilename")
    ds = ds_cls(rows, a.roots)
    gts = [ds[i]["im_gt"][0].numpy() for i in range(len(ds))]
    std = [float(g.std()) for g in gts]
    n = len(gts)
    cols = min(n, 7)
    nr = (n + cols - 1) // cols
    fig, axes = plt.subplots(nr, cols, figsize=(2.2 * cols, 2.5 * nr), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (g, s, name) in enumerate(zip(gts, std, rows.SourceFilename)):
        axes.ravel()[k].imshow(g, cmap="gray", vmin=0, vmax=1)
        axes.ravel()[k].set_title("%s\nstd %.3f" % (name, s), fontsize=7)
    fig.suptitle("USAF/target ground truths (centre position, 0 µm). Pick one with --usaf_source NAME.", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "usaf_candidates.png"), dpi=120)
    plt.close(fig)
    return rows.SourceFilename.values[int(np.argmax(std))]


def load_scores(a, labels):
    from plot_overall import load
    parts = []
    if a.infocus:
        parts.append(load(a.infocus))
    if a.depths:
        parts.append(load(a.depths))
    if not parts:
        raise SystemExit("gain/median/spread rows need --infocus and/or --depths score files")
    df = pd.concat(parts, ignore_index=True).copy()
    miss = [l for l in labels if "psnr_" + l not in df]
    if miss:
        raise SystemExit("Score files lack %s; pass every run's files to --infocus/--depths" % miss)
    ps = df[["psnr_" + l for l in labels]]
    keep = ~df.SourceFilename.map(is_usaf) & (ps.max(axis=1) < 40)
    return df[keep].assign(gain=df["psnr_" + a.feature] - df.psnr_B0, spread=ps.max(axis=1) - ps.min(axis=1))


def select(a, man, ds_cls, labels):
    items = a.rows or PRESETS[a.preset]
    out, scores, src = [], None, None
    for it in items:
        kind, _, arg = it.partition(":")
        if kind == "usaf":
            if src is None:
                src = a.usaf_source or pick_usaf_source(man, a, ds_cls)
                print("USAF source: %s" % src)
            rc, depth = arg.split(":")
            r, c = (int(v) for v in rc.split(","))
            out.append((one(man, src, r, c, int(depth)), ""))
            continue
        if kind not in ("gain", "median", "spread"):
            out.append((it, ""))           # an exact file name
            continue
        if scores is None:
            scores = load_scores(a, labels)
        if kind == "gain":
            q = float(arg)
            df, col, rule = scores, "gain", "%s gain over B0, %d%s percentile" % (a.feature, round(100 * q), "th")
        elif kind == "median":
            d = int(arg)
            df, q, col = scores[scores.Depth_um.abs() == d], 0.5, "gain"
            rule = "%s median gain over B0 at ±%d µm" % (a.feature, d)
        else:
            q = float(arg) if arg else 0.99
            df, col, rule = scores, "spread", "PSNR spread between models, %d%s percentile" % (round(100 * q), "th")
        if df.empty:
            raise SystemExit("No scored crops for %s" % it)
        row = df.loc[(df[col] - df[col].quantile(q)).abs().idxmin()]
        print("%-12s -> %s (%s = %+.2f dB)" % (it, row.Filename, col, row[col]))
        out.append((row.Filename, rule))
    return out


def tech_label(r, rule):
    lines = [r.SourceFilename, "grid (%d,%d)%s, %+d µm" % (r.GridRow, r.GridColumn,
                                                          ", held-out" if r.Heldout else "", int(r.Depth_um)),
             r.Filename]
    if rule:
        lines.append("pick: " + rule)
    return "\n".join(textwrap.fill(s, 30) for s in lines)


def poster_labels(rows):
    """Short labels for a poster: USAF target / Microscopy image k, then (row,col), held-out, depth."""
    names, k = {}, 0
    out = []
    for _, r in rows.iterrows():
        if is_usaf(r.SourceFilename):
            name = "USAF target"
        else:
            if r.SourceFilename not in names:
                k += 1
                names[r.SourceFilename] = "Microscopy image %d" % k
            name = names[r.SourceFilename]
        d = int(r.Depth_um)
        depth = "0 µm" if d == 0 else ("%+d µm" % d).replace("-", "\u2212")
        out.append("%s\n(%d,%d)%s, %s" % (name, r.GridRow, r.GridColumn, " held-out" if r.Heldout else "", depth))
    return out


def draw(rows, imgs, scores, cols, labels, out, poster, plt):
    n, m = len(rows), len(cols)
    lw = 0.55 if poster else 2.2
    H = 2.6 * n + 0.9
    fig = plt.figure(figsize=(lw + 2.45 * m, H))
    gs = fig.add_gridspec(n, m, left=lw / (lw + 2.45 * m), right=0.995, top=1 - 0.55 / H,
                          bottom=0.35 / H, wspace=0.04, hspace=0.06)
    fs_title, fs_metric, fs_row = (12, 9, 10.5) if poster else (10, 7.5, 7.5)
    for i in range(n):
        best = max((j for j in range(m) if scores[i][j] is not None and j > 0), key=lambda j: scores[i][j][0])
        for j in range(m):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(imgs[i][j], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(cols[j], fontsize=fs_title, fontweight="bold" if poster else "normal")
            if scores[i][j] is not None:
                p, s = scores[i][j]
                txt = ("PSNR %.1f dB\nMS-SSIM %.2f" % (p, s)) if poster else ("%.2f dB  %.3f" % (p, s))
                ax.text(0.03, 0.03, txt, transform=ax.transAxes, fontsize=fs_metric, color="white", va="bottom",
                        fontweight="bold" if (poster and j == best) else "normal",
                        bbox=dict(facecolor="black", alpha=0.6, lw=0, pad=2))
            if j == 0 and poster:      # vertical, to save width on a poster
                ax.set_ylabel(labels[i], fontsize=fs_row + 1, linespacing=1.3)
            elif j == 0:
                ax.text(-0.06, 0.5, labels[i], transform=ax.transAxes, ha="right", va="center", fontsize=fs_row,
                        linespacing=1.35)
    note = ("PSNR / MS-SSIM against the ground truth (higher is better; best reconstruction in bold). "
            "All panels share the same grey scale." if poster else
            "Each panel: PSNR / MS-SSIM against the ground truth. All panels on the same 0-1 grey scale.")
    fig.text(0.5, 0.08 / H, note, ha="center", va="bottom", fontsize=9 if poster else 8)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def find_candidates(a, man, ds_cls, labels, names, plt):
    """Contact sheet of crops with a large spread/gain that also show the most detail (ground truth)."""
    sc = load_scores(a, labels)
    col = a.find
    sc = sc[sc[col] >= sc[col].quantile(a.min_q)].sort_values(col, ascending=False).head(400)
    rows = man.set_index("Filename").loc[sc.Filename].reset_index()
    ds = ds_cls(rows, a.roots)
    detail = []
    for i in range(len(ds)):
        g = ds[i]["im_gt"][0].numpy()
        detail.append(float(np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()))
    sc = sc.assign(detail=detail)
    sc = sc.sort_values("detail", ascending=False).drop_duplicates("SourceFilename").head(a.top)
    n = len(sc)
    cols = 6
    nr = (n + cols - 1) // cols
    fig, axes = plt.subplots(nr, cols, figsize=(2.6 * cols, 3.1 * nr), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    rows = rows.set_index("Filename")
    for k, (_, r) in enumerate(sc.iterrows()):
        sub = ds_cls(rows.loc[[r.Filename]].reset_index(), a.roots)
        axes.ravel()[k].imshow(sub[0]["im_gt"][0].numpy(), cmap="gray", vmin=0, vmax=1)
        dbs = " / ".join("%.1f" % r["psnr_" + l] for l in labels)
        axes.ravel()[k].set_title("%s\n%s (%d,%d) %+d µm\n%s dB" % (r.Filename, r.SourceFilename[:26], r.GridRow,
                                  r.GridColumn, int(r.Depth_um), dbs), fontsize=6.5)
    fig.suptitle("Candidates: %s at or above the %d%s percentile, most detailed ground truths first (one per "
                 "source image). dB = %s. Pass a file name to --rows."
                 % (col, round(100 * a.min_q), "th", " / ".join(names.get(l, l) for l in labels)), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = os.path.join(a.out_dir, "candidates_%s.png" % col)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    sc.drop(columns=[c for c in sc.columns if c.startswith(("ssim_",))]).to_csv(
        out.replace(".png", ".csv"), index=False)
    print(sc[["Filename", "SourceFilename", "GridRow", "GridColumn", "Depth_um", col, "detail"]
             + ["psnr_" + l for l in labels]].round(2).to_string(index=False))
    print("saved %s" % out)


def main():
    a = get_args()
    os.makedirs(a.out_dir, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from pytorch_msssim import ms_ssim
    from manifest_dataset import ManifestDataset, normalize_coords
    from eval_strategy1 import load_model, call
    from models_m2 import M2Net

    class RowsDataset(ManifestDataset):
        """ManifestDataset over an in-memory table of manifest rows."""
        def __init__(self, rows, roots):
            import json
            self.rows = rows.reset_index(drop=True)
            with open(roots) as f:
                self.roots = json.load(f)
            xn, yn = normalize_coords(self.rows.SensorX_px.values, self.rows.SensorY_px.values)
            self.coords = np.stack([xn, yn], axis=1).astype(np.float32)

    models = [tuple(m.split("=", 1)) if "=" in m else (m, m) for m in a.models]
    a.feature = a.feature or models[0][0]
    if a.find:
        find_candidates(a, manifests(a), RowsDataset, ["B0"] + [l for l, _ in models], dict(models), plt)
        return
    if a.poster_names and len(a.poster_names) != len(models):
        raise SystemExit("--poster_names needs one name per --models entry")
    man = manifests(a)
    picks = select(a, man, RowsDataset, ["B0"] + [l for l, _ in models])
    if a.poster_labels and len(a.poster_labels) != len(picks):
        raise SystemExit("--poster_labels needs one label per row (%d rows)" % len(picks))
    rows = man.set_index("Filename").loc[[f for f, _ in picks]].reset_index()
    ds = RowsDataset(rows, a.roots)

    device = torch.device(P.default_device(a.device))
    paths = {"B0": ("ckpt", P.B0_CHECKPOINT)}
    paths.update({k: ("ckpt", v) for k, v in (x.split("=", 1) for x in a.ckpt)})
    paths.update({k: ("m2", v) for k, v in (x.split("=", 1) for x in a.m2)})
    cols = [("Input", None), ("B0", "B0")] + [(name, lab) for lab, name in models]
    poster_cols = ["Raw capture (input)", "Baseline (B0)"] + [x.replace("|", "\n") for x in
                                                              (a.poster_names or [n for _, n in models])]
    if not a.no_gt:
        cols.append(("Ground truth", None))
        poster_cols.append("Ground truth")
    nets = {}
    for _, lab in cols:
        if lab is None or lab in nets:
            continue
        if lab not in paths:
            raise SystemExit("No checkpoint for %s: give --ckpt %s=PATH or --m2 %s=PATH" % (lab, lab, lab))
        kind, path = paths[lab]
        nets[lab] = (M2Net(path, device), "M2") if kind == "m2" else load_model(path, device)

    def score(x, gt):
        mse = float(((x - gt) ** 2).mean().clamp_min(1e-12))
        return 10 * np.log10(1 / mse), float(ms_ssim(x, gt, data_range=1.0, size_average=True))

    imgs, scores, table = [], [], []
    with torch.no_grad():
        for i in range(len(picks)):
            it = ds[i]
            r = ds.rows.iloc[i]
            meas, gt = it["meas"][None].to(device), it["im_gt"][None].to(device)
            coords = it["coords"][None].to(device)
            ri, rs = [], []
            for name, lab in cols:
                if name == "Input":
                    img = meas
                elif name == "Ground truth":
                    img = gt
                else:
                    net, kind = nets[lab]
                    img = call(net, kind, meas, coords, [int(r.PSF_ID)]).clamp(0, 1)
                ri.append(img[0, 0].cpu().numpy())
                if name == "Ground truth":
                    rs.append(None)
                    continue
                p, s = score(img, gt)
                rs.append((p, s))
                table.append({"row": i + 1, "pick": picks[i][1], "Filename": r.Filename, "source": r.SourceFilename,
                              "row_col": "(%d,%d)" % (r.GridRow, r.GridColumn), "heldout": int(r.Heldout),
                              "depth_um": int(r.Depth_um), "column": name, "psnr": p, "msssim": s})
            imgs.append(ri)
            scores.append(rs)

    stem = a.name or ("examples_custom" if a.rows else "examples_%s" % a.preset)
    tech = [tech_label(ds.rows.iloc[i], picks[i][1]) for i in range(len(picks))]
    post = ([l.replace("|", "\n") for l in a.poster_labels] if a.poster_labels
            else poster_labels(ds.rows))
    draw(ds.rows, imgs, scores, [c for c, _ in cols], tech, os.path.join(a.out_dir, stem + ".png"), False, plt)
    draw(ds.rows, imgs, scores, poster_cols, post, os.path.join(a.out_dir, stem + "_poster.png"), True, plt)
    t = pd.DataFrame(table)
    t.to_csv(os.path.join(a.out_dir, stem + ".csv"), index=False)
    pd.set_option("display.width", 200)
    print(t.pivot_table(index=["row", "source"], columns="column", values="psnr", sort=False).round(2).to_string())
    print("saved %s(.png, _poster.png, .csv)" % os.path.join(a.out_dir, stem))


if __name__ == "__main__":
    main()
