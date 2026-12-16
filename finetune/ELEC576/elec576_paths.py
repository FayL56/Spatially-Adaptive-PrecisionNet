"""
elec576_paths.py - locate the original PrecisionNet code and the B0 checkpoint without editing them.

New code lives in ELEC576_project/finetune/ELEC576/. The original model code (models/) and the
B0 checkpoint (saved_data/) stay in the untouched PV_v2/finetune/ folder. This module finds that
folder and puts it on sys.path, so `import models.resunet_vb2` works from any working directory.

Search order for the original finetune folder (first one that contains models/resunet_vb2.py):
    1. $PV_FINETUNE, if set
    2. ELEC576_project/finetune            (if models/ was copied there)
    3. <parent of ELEC576_project>/finetune (GPU machine layout: PV_v2/ELEC576_project, PV_v2/finetune)
    4. <parent of ELEC576_project>          (laptop copy layout: PV_v2/finetune/ELEC576_project)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))                # .../ELEC576_project/finetune/ELEC576
PROJECT_FINETUNE = os.path.dirname(HERE)                          # .../ELEC576_project/finetune
PROJECT = os.path.dirname(PROJECT_FINETUNE)                       # .../ELEC576_project


def _find_original_finetune():
    candidates = [os.environ.get("PV_FINETUNE"), PROJECT_FINETUNE,
                  os.path.join(os.path.dirname(PROJECT), "finetune"), os.path.dirname(PROJECT)]
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "models", "resunet_vb2.py")):
            return os.path.abspath(c)
    raise FileNotFoundError("Could not find the original finetune folder (with models/resunet_vb2.py). "
                            "Searched: %s. Set the PV_FINETUNE environment variable to it."
                            % [c for c in candidates if c])


ORIG_FINETUNE = _find_original_finetune()
B0_CHECKPOINT = os.path.join(ORIG_FINETUNE, "saved_data", "finetuned_20261030_probe3", "model.pt")
MANIFESTS = os.path.join(HERE, "manifests")
RUNS = os.path.join(HERE, "runs")

for _p in (ORIG_FINETUNE, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def default_device(requested=None):
    """GPU 1 (GPU 0 drives the display). If CUDA_VISIBLE_DEVICES is set, PyTorch renumbers the
    visible GPUs from 0, so the default becomes cuda:0. An explicit --device always wins."""
    if requested:
        return requested
    return "cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() else "cuda:1"
