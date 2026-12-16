"""
build_manifest.py - build the Strategy 1 training/validation lists (manifests) from two datasets.

    infocus : ELEC576_realPSF_center_infocus_coordinate   (0 um, all 25 grid positions)
    full    : ELEC576_realPSF_center_full_coordinate      (-200..+200 um, 9 depths; PSFs 01/05/21 absent)

Training set (B1 and M1 use the same file):
    * all infocus train crops at the 20 seen positions (held-out positions dropped entirely)
    * plus extra crops from the full dataset at OTHER depths, seen positions only, sized to
      --extra_frac of the infocus part (default 20%), spread evenly over depths and, within a
      depth, evenly over the positions available there. Fixed seed.
    * full-dataset crops that could duplicate an infocus crop are excluded first:
      Depth_um == 0, and any crop rendered with PSF stack layer 5 (the nominal 0 um layer).

Validation lists (nothing is sampled, nothing is dropped):
    * val_infocus.csv : infocus val, 0 um, all 25 positions  -> headline numbers, B0 comparison
    * val_depths.csv  : full val, all depths and positions    -> per-depth check

Every row carries Root (infocus | full) and Heldout (0 | 1). Paths in the CSVs stay relative to
their dataset folder; data_roots.json maps Root -> folder, so the lists work on any machine
after editing that one file.

Usage (from ELEC576_project/finetune):
    python ELEC576/build_manifest.py
    python ELEC576/build_manifest.py --extra_frac 0.2 --seed 0
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))                  # .../ELEC576_project/finetune/ELEC576
PROJECT = os.path.dirname(os.path.dirname(HERE))                    # .../ELEC576_project
DATA = os.path.join(PROJECT, "forwardModel", "Training_Data")
DEFAULT_INFOCUS = os.path.join(DATA, "ELEC576_realPSF_center_infocus_coordinate")
DEFAULT_FULL = os.path.join(DATA, "ELEC576_realPSF_center_full_coordinate")

# Agreed in the Strategy 1 protocol (row, col); dropped from training at every depth.
HELDOUT = [(1, 3), (3, 1), (2, 5), (5, 2), (4, 4)]
NOMINAL_INFOCUS_LAYER = 5

COLUMNS = ["Root", "Split", "Filename", "SourceFilename", "CapturePath", "GroundTruthPath",
           "PSF_ID", "GridRow", "GridColumn", "SensorX_px", "SensorY_px", "Depth_um",
           "StackLayer", "Heldout"]


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--infocus_root", default=DEFAULT_INFOCUS)
    p.add_argument("--full_root", default=DEFAULT_FULL)
    p.add_argument("--infocus_metadata", default=None, help="Default: <infocus_root>/dataset_metadata.csv")
    p.add_argument("--full_metadata", default=None, help="Default: <full_root>/dataset_metadata.csv")
    p.add_argument("--extra_frac", type=float, default=0.2,
                   help="Other-depth crops added, as a fraction of the infocus training crops.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default=os.path.join(HERE, "manifests"))
    return p.parse_args()


def heldout_flag(df):
    keys = set(HELDOUT)
    return np.array([(r, c) in keys for r, c in zip(df.GridRow, df.GridColumn)], dtype=int)


def load(path, root_key):
    df = pd.read_csv(path)
    df["Root"] = root_key
    if "SelectedStackLayer" in df:
        df["StackLayer"] = df["SelectedStackLayer"]
    else:
        df["StackLayer"] = NOMINAL_INFOCUS_LAYER if root_key == "infocus" else -1
    df["Heldout"] = heldout_flag(df)
    return df


def spread(total, n_bins):
    """Split `total` into n_bins integers that differ by at most 1."""
    base, rem = divmod(total, n_bins)
    return [base + (1 if i < rem else 0) for i in range(n_bins)]


def main():
    a = get_args()
    rng = np.random.default_rng(a.seed)
    inf = load(a.infocus_metadata or os.path.join(a.infocus_root, "dataset_metadata.csv"), "infocus")
    full = load(a.full_metadata or os.path.join(a.full_root, "dataset_metadata.csv"), "full")

    # sanity: same source-image split in both datasets
    for s in ("train", "val"):
        si, sf = set(inf.SourceFilename[inf.Split == s]), set(full.SourceFilename[full.Split == s])
        if si != sf:
            raise SystemExit("Source images in split %r differ between the two datasets" % s)
    if set(inf.SourceFilename[inf.Split == "train"]) & set(inf.SourceFilename[inf.Split == "val"]):
        raise SystemExit("A source image appears in both train and val")
    if not (inf.Depth_um == 0).all():
        raise SystemExit("The infocus metadata should contain 0 um only")

    # ---- training
    base = inf[(inf.Split == "train") & (inf.Heldout == 0)]
    pool = full[(full.Split == "train") & (full.Heldout == 0) & (full.Depth_um != 0)
                & (full.StackLayer != NOMINAL_INFOCUS_LAYER)]
    n_extra = int(round(a.extra_frac * len(base)))
    depths = sorted(pool.Depth_um.unique())
    picks = []
    for depth, n_depth in zip(depths, spread(n_extra, len(depths))):
        pd_ = pool[pool.Depth_um == depth]
        positions = sorted(set(zip(pd_.GridRow, pd_.GridColumn)))
        for (r, c), n_pos in zip(positions, spread(n_depth, len(positions))):
            cell = pd_[(pd_.GridRow == r) & (pd_.GridColumn == c)]
            if n_pos > len(cell):
                raise SystemExit("Not enough crops at depth %g, position (%d,%d)" % (depth, r, c))
            picks.append(cell.iloc[rng.choice(len(cell), n_pos, replace=False)])
    extra = pd.concat(picks)
    train = pd.concat([base, extra])[COLUMNS].reset_index(drop=True)

    # ---- validation
    val_inf = inf[inf.Split == "val"][COLUMNS].reset_index(drop=True)
    val_dep = full[full.Split == "val"][COLUMNS].reset_index(drop=True)

    os.makedirs(a.out_dir, exist_ok=True)
    train.to_csv(os.path.join(a.out_dir, "train_manifest.csv"), index=False)
    val_inf.to_csv(os.path.join(a.out_dir, "val_infocus.csv"), index=False)
    val_dep.to_csv(os.path.join(a.out_dir, "val_depths.csv"), index=False)
    with open(os.path.join(a.out_dir, "data_roots.json"), "w") as f:
        json.dump({"infocus": a.infocus_root.replace("\\", "/"),
                   "full": a.full_root.replace("\\", "/")}, f, indent=2)

    # ---- summary
    L = ["Strategy 1 manifests (seed %d, extra_frac %.2f)" % (a.seed, a.extra_frac),
         "Held-out positions (row,col), dropped from training: %s" % HELDOUT, "",
         "train_manifest.csv: %d crops" % len(train),
         "  infocus 0 um, 20 seen positions: %d" % len(base),
         "  full, other depths:              %d (%.1f%%)" % (len(extra), 100.0 * len(extra) / len(base)),
         "  full pool after exclusions:      %d (dropped 0 um and stack-layer-5 crops)" % len(pool), "",
         "Other-depth crops by depth (positions available):"]
    for depth in depths:
        sel = extra[extra.Depth_um == depth]
        L.append("  %+5d um: %5d crops over %2d positions"
                 % (depth, len(sel), len(set(zip(sel.GridRow, sel.GridColumn)))))
    L += ["", "val_infocus.csv: %d crops (%d source images x 25 positions)"
          % (len(val_inf), val_inf.SourceFilename.nunique()),
          "val_depths.csv:  %d crops (%d depths)" % (len(val_dep), val_dep.Depth_um.nunique()),
          "", "Training crops per grid position (all depths):"]
    counts = train.groupby(["GridRow", "GridColumn"]).size()
    for r in range(1, 6):
        L.append("  " + " ".join("%6s" % (counts.get((r, c), "--")) for c in range(1, 6)))
    txt = "\n".join(L) + "\n"
    with open(os.path.join(a.out_dir, "manifest_summary.txt"), "w") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
