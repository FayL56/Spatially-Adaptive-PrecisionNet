"""
models_m2.py - load the teammate's M2 (PSF-conditioned adaptive convolution) for eval_strategy1.py.

M2's code is used read-only from its strategy2 folder. That folder has its own, modified
models/resunet_vb2.py (plus models/psf_adaptive.py), which clashes by name with the original
models/ package used by B0/B1/M1. So M2 is built inside a short import "sandbox": the original
models.* modules are set aside, strategy2 is put first on sys.path, M2 is built and its weights are
loaded, then the original modules are put back. The built network keeps working afterwards.

M2 is conditioned on the measured in-focus PSF of each crop's position (looked up by PSF_ID from
calibration_infocus.npz), exactly as in the teammate's evaluate script. Crops at other depths get
the in-focus PSF of their position, the same way M1 gets its position coordinates.

strategy2 folder search order (first one with method2_model.py and models/resunet_vb2.py):
    1. $M2_SOURCE, if set
    2. ELEC576_project/finetune/strategy2     (GPU machine layout)
    3. ELEC576_project/finetune/ELEC576/strategy2
"""
import contextlib
import json
import os
import sys

import elec576_paths as P

DEFAULT_ARCH = {"mode": "adaptive", "bases": 4, "psf_hidden": 16, "psf_size": 64,
                "placement": "bottleneck", "pointwise": False}


def find_source():
    cands = [os.environ.get("M2_SOURCE"), os.path.join(P.PROJECT_FINETUNE, "strategy2"),
             os.path.join(P.HERE, "strategy2")]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "method2_model.py")) \
                and os.path.isfile(os.path.join(c, "models", "resunet_vb2.py")):
            return os.path.abspath(c)
    raise FileNotFoundError("M2 code not found (need method2_model.py and models/resunet_vb2.py). Searched: %s. "
                            "Set M2_SOURCE to the strategy2 folder." % [c for c in cands if c])


@contextlib.contextmanager
def _strategy2_imports(src):
    clash = lambda k: k == "models" or k.startswith("models.")
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if clash(k)}
    sys.path.insert(0, src)
    try:
        yield
    finally:
        sys.path.remove(src)
        for k in [k for k in list(sys.modules) if clash(k)]:
            sys.modules["_m2_" + k] = sys.modules.pop(k)     # keep M2's modules alive under another name
        sys.modules.update(saved)


def _arch_for(ckpt):
    """Architecture from the run's training_config.json (next to the checkpoint or one level up)."""
    d = os.path.dirname(os.path.abspath(ckpt))
    for f in (os.path.join(d, "training_config.json"), os.path.join(os.path.dirname(d), "training_config.json")):
        if os.path.isfile(f):
            with open(f) as fh:
                cfg = json.load(fh)
            if "architecture" in cfg:
                return dict(cfg["architecture"]), f
    return dict(DEFAULT_ARCH), "default"


class M2Net:
    """Callable wrapper: net(meas, psf_ids) -> reconstruction. psf_ids: sequence of ints (1..25)."""

    def __init__(self, ckpt, device, calibration=None):
        import torch
        src = find_source()
        arch, arch_from = _arch_for(ckpt)
        if arch.get("mode") != "adaptive":
            raise ValueError("Expected an adaptive M2 architecture, got %s" % arch)
        cal_path = calibration or os.path.join(src, "calibration_infocus.npz")
        with _strategy2_imports(src):
            from method2_model import build_model
            from psf_calibration import PSFCalibration
            net = build_model(arch)
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
                sd = sd["model"]
            net.load_state_dict(sd, strict=True)
            self.cal = PSFCalibration(cal_path)
        self.net = net.to(device).eval()
        self.device = device
        self.source, self.arch, self.arch_from, self.cal_path = src, arch, arch_from, cal_path

    def check_positions(self, rows):
        """PSF_ID in the manifest must be the calibration entry for that grid position."""
        for pid, r, c in rows[["PSF_ID", "GridRow", "GridColumn"]].drop_duplicates().itertuples(index=False):
            g = tuple(int(v) for v in self.cal.grid[self.cal.index[int(pid)]])
            if g != (int(r), int(c)):
                raise ValueError("PSF_ID %d is grid %s in the calibration but (%d,%d) in the manifest" % (pid, g, r, c))

    def __call__(self, meas, psf_ids):
        ctx = self.cal.local_context([int(i) for i in psf_ids], self.device, interpolate_missing=False)
        return self.net(meas, ctx)

    def parameters(self):
        return self.net.parameters()
