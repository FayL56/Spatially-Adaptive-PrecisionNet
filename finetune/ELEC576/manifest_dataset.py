"""
manifest_dataset.py - PyTorch dataset that reads crops listed in a manifest CSV (build_manifest.py).

Each row names its dataset folder by key (Root column); manifests/data_roots.json maps the key to
the folder on this machine. Images are loaded exactly as in models/dataset.py (uint8 PNG / 255,
shape 1 x H x W), and each item also carries the PSF position as normalized coordinates in
[-1, 1], using fixed constants from the 25 calibration points (never recomputed from a subset):

    x_n = 2 (SensorX_px - 1199) / (3992 - 1199) - 1
    y_n = 2 (SensorY_px -  493) / (3280 -  493) - 1

B1 ignores 'coords'; M1 feeds it to the position encoder. Depth is deliberately not returned.

    from ELEC576.manifest_dataset import ManifestDataset
    ds = ManifestDataset("ELEC576/manifests/train_manifest.csv")
    item = ds[0]   # {'meas': 1xHxW, 'im_gt': 1xHxW, 'coords': (2,), 'idx': int}
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

X_MIN, X_MAX = 1199.0, 3992.0
Y_MIN, Y_MAX = 493.0, 3280.0

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOTS = os.path.join(HERE, "manifests", "data_roots.json")


def normalize_coords(x_px, y_px):
    x = 2.0 * (np.asarray(x_px, dtype=np.float32) - X_MIN) / (X_MAX - X_MIN) - 1.0
    y = 2.0 * (np.asarray(y_px, dtype=np.float32) - Y_MIN) / (Y_MAX - Y_MIN) - 1.0
    return x, y


class ManifestDataset(Dataset):
    def __init__(self, manifest_csv, roots_json=DEFAULT_ROOTS, query=None, check_files=True):
        """query: optional pandas query string to select rows, e.g. "Heldout == 0" or "Depth_um == 0"."""
        self.rows = pd.read_csv(manifest_csv)
        if query:
            self.rows = self.rows.query(query)
        self.rows = self.rows.reset_index(drop=True)
        with open(roots_json) as f:
            self.roots = json.load(f)
        missing_keys = set(self.rows.Root) - set(self.roots)
        if missing_keys:
            raise KeyError("Root keys %s are not in %s" % (sorted(missing_keys), roots_json))
        xn, yn = normalize_coords(self.rows.SensorX_px.values, self.rows.SensorY_px.values)
        self.coords = np.stack([xn, yn], axis=1).astype(np.float32)
        if check_files:
            self._check_first_files()

    def _path(self, root_key, rel):
        return os.path.join(self.roots[root_key], *str(rel).replace("\\", "/").split("/"))

    def _check_first_files(self):
        for key, grp in self.rows.groupby("Root"):
            r = grp.iloc[0]
            for rel in (r.CapturePath, r.GroundTruthPath):
                p = self._path(key, rel)
                if not os.path.isfile(p):
                    raise FileNotFoundError("Missing %s (check data_roots.json for %r)" % (p, key))

    def __len__(self):
        return len(self.rows)

    def _load(self, root_key, rel):
        import skimage.io
        im = skimage.io.imread(self._path(root_key, rel))
        if im.dtype != np.uint8 or im.ndim != 2:
            raise ValueError("Expected 2-D uint8 PNG, got %s %s for %s" % (im.dtype, im.shape, rel))
        return torch.from_numpy(im.astype("float32") / 255.).unsqueeze(0)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        return {"meas": self._load(r.Root, r.CapturePath),
                "im_gt": self._load(r.Root, r.GroundTruthPath),
                "coords": torch.from_numpy(self.coords[i]),
                "idx": i}


if __name__ == "__main__":
    # quick check: python ELEC576/manifest_dataset.py [manifest.csv]
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "manifests", "train_manifest.csv")
    ds = ManifestDataset(path)
    print("%d crops from %s" % (len(ds), path))
    print(ds.rows.groupby(["Root", "Depth_um"]).size().to_string())
    for i in (0, len(ds) - 1):
        it = ds[i]
        print("item %d: meas %s, im_gt %s, coords %s, depth %g um, pos (%d,%d)"
              % (i, tuple(it["meas"].shape), tuple(it["im_gt"].shape), it["coords"].numpy().round(3),
                 ds.rows.Depth_um[i], ds.rows.GridRow[i], ds.rows.GridColumn[i]))
