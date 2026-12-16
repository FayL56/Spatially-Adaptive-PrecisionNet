# Independent M2 position holdout experiment

**Prepared only. No model checks, smoke test, training or evaluation have been run.**

This implementation follows the position-holdout command's explicit **0-um-only**
training requirement. The shared protocol supplies metadata, splits, metrics and
reference definitions; its mix50 training recommendation is intentionally not
used in this independent experiment. Do not present this as a depth-matched M1
architecture comparison.

## Files and preservation

- Entry point: `training_M2_position_holdout.py`.
- Original M2 modules are imported read-only from `../../strategy2/`.
- Backup: sibling `../M2_backup_before_position_holdout/`; 164 original files were
  copied and their SHA-256 checksums verified before adding this experiment.
- That backup includes original best, final, resume/intermediate checkpoints,
  configurations, logs, source files, calibration export and evaluation results.
- Git inspection reported no Git repository, so no commit ID is available.
- New outputs stay under this experiment's config, manifests, checkpoints, logs,
  evaluation, figures and reports directories. Shared data and manifests are not
  edited. Python bytecode writing to original modules is disabled.

## Data and default training configuration

| Item | Setting |
| --- | --- |
| Training | 43,860 crops, 2,193 sources, 20 positions, depth 0 only |
| Selection | 4,860 crops, 243 separate sources, seen20, depth 0 only |
| Reporting | 6,075 crops, all25, including 1,215 held-out crops |
| Held out | (1,3), (2,5), (3,1), (4,4), (5,2); PSF IDs 3, 10, 11, 19, 22 |
| Corner (1,1) | Included in training |
| Initialization | Original M2 random constructor weights; no pretrained checkpoint |
| Architecture | Original adaptive bottleneck, four bases, unchanged encoder/backbone |
| Optimizer/loss | Adam; MSE + 0.2 L1; all parameters trainable |
| Batch/seed/augmentation | 20 / 0 / none |
| Budget | 300 epochs; constant learning rate |
| Learning rate | All parameters 1e-4, matching the previous M2 run |
| Checkpoints | Every five epochs; final; best by seen0 validation loss; last/resume |
| Device | Physical GPU 0 pinned by UUID; exposed as cuda:0 |

The user requested the previous M2 training recipe: **random initialization,
300 epochs, Adam with LR 1e-4 for every parameter**. B0 is an evaluation reference
only; no B0 or prior M2 weights initialize this run. The five held-out positions
remain excluded from all optimizer steps and checkpoint selection. Comparisons
with B1/M1 have different initialization, depths and budgets and are descriptive.
The original M2 architecture's adaptive gate still starts at zero, as before.
Edit configuration **before** prepare, not during a run. Fingerprints invalidate
the checks if configuration, manifests, inputs or local source code changes.

Only the measured in-focus PSF enters M2 conditioning. Depth/stack layer/grid
coordinates do not enter the network as extra inputs. The PSF ID selects an
existing measured calibration; it is not a learned per-position embedding.

## Explicit execution order — commands for the user, not executed during setup

Open **Anaconda Prompt**, then:

```bat
conda activate finetune
cd /d C:\Users\fayl\PV_V2_calib\PV_v2\ELEC576_project\finetune\ELEC576\M2_position_holdout_20train_5test
```

1. Run the full preflight, including original/backup fixed-input output equality,
   lossless measured-PSF mapping/orientation/centering checks, no-leakage/count/file
   checks, and zero-gate identity against the same freshly randomized backbone:

```bat
python training_M2_position_holdout.py prepare
```

2. Run two **isolated** seen-position optimizer steps to check finite gradients,
   PSF encoder gradient flow, and checkpoint round-trip. Smoke weights are never
   used to initialize real training:

```bat
python training_M2_position_holdout.py smoke
```

3. Only after both phases pass, manually launch training:

```bat
python training_M2_position_holdout.py train
```

Resume only this isolated run, with identical configuration:

```bat
python training_M2_position_holdout.py train --resume
```

4. After the configured training budget is complete, explicitly run evaluation:

```bat
python evaluate_M2_position_holdout.py --evaluate
```

5. Explicitly plot saved evaluation metrics and write the final report:

```bat
python plot_M2_position_holdout.py --plot
```

No phase silently starts the next phase. Calling a script without a required
phase/flag only prints an argument error. No old all25 M2 checkpoint can be used
as a training resume checkpoint. Training refuses to overwrite an existing run
unless its own verified `last.pt` is explicitly resumed.

## Outputs

- `manifests/train_infocus_20positions.csv`: separate immutable input list.
- `reports/setup_status.json`: static checks performed during editing.
- `reports/prepare_status.json`, `reports/smoke_status.json`: written only if the
  corresponding explicit runtime checks actually pass.
- `training_log.csv`, `logs/train.log`: training progress and actual budget.
- `checkpoint_metadata.json`: selected epoch/loss, hashes, samples and steps.
- `checkpoints/best_model.pt`, `final_model.pt`, `epoch_005.pt` etc., `last.pt`.
- `evaluation/per_crop_metrics.csv`: all models/ablations; selected/final new M2.
- `evaluation/shared_scores_<label>.csv`: exactly the shared-protocol columns
  `Filename, psnr_<label>, msssim_<label>, ssim_<label>` for merging.
- Per-position/regional/seen-heldout/paired/bootstrap/ablation/runtime CSVs.
- `figures/`: absolute PSNR/SSIM/MS-SSIM, difference maps, heldout comparisons,
  distributions, aligned galleries/error maps, loss curves, PSF ablation and maps.
- `reports/position_holdout_summary.md`: generated only after explicit evaluation.

Default reference comparisons use **lowest-seen-validation-loss** B1 mix50 and
M1 mix50+jitter checkpoints, not the author's curve-selected epoch44 M1. This is
documented in configuration and output. Original all25 M2 is descriptive only.
Missing optional references are disclosed; missing required inputs stop the run.

The five held-out measured PSFs are supplied only in gradient-free evaluation.
This new network starts from random weights and never trains on the five
held-out positions. Their measured PSFs are still supplied at inference, so this
is calibrated-PSF generalization, not restoration without calibration. B0/M1
references have their own prior PSF exposure. Source images in validation
are never trained on. Selection/reporting share validation sources, as required.

Full-frame timing uses the updated shared rule: 3072 square, three warmups,
20 synchronized repeats, cuDNN benchmark off, FP32/default TF32. Without a verified
sensor affine, M2/M1 timing uses a constant center context and is labeled as an
execution benchmark, not validated whole-FOV spatial conditioning.

Dependencies reuse the existing `finetune` environment: torch, numpy, pandas,
Pillow, einops, matplotlib, pytorch_msssim, h5py. No package was installed or
environment changed during setup.
