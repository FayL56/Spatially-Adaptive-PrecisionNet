# M2 results analysis

## Assessment

**Classification: INCONCLUSIVE.** Observed reconstruction differences are measurable, but this run does not isolate the effect of the M2 architecture because training protocols differ.

M2 completed **300/300 epochs and 822,600 optimizer steps**. Its saved selected checkpoint is epoch **263**, selected using validation loss over **all 25 positions**. The final epoch is 300. This assessment evaluates the selected checkpoint without selecting a new one based on corner scores.

The user-supplied `finetune/saved_data/finetuned_20261030_probe3/model.pt` is called **B0** in the common protocol, even though its directory name includes “finetuned.” **B1** is the separate Strategy 1 fine-tuned control in `ELEC576_project/finetune/ELEC576/runs/b1/`.

## Main results: identical 6,075 validation pairs

Each model receives the same 243 validation sources at all 25 PSF positions. Ground truth/capture files, uint8/255 scaling, output clipping to [0,1], zero border, and depth 0 are identical. PSNR and the `pytorch_msssim` MS-SSIM/SSIM implementations follow `eval_baseline2.py`. The B0 corner result reproduces the historical reference (23.87 dB, 0.747 MS-SSIM), an independent check of this evaluation pipeline.

| Model | PSNR | MS_SSIM | SSIM | FailureRate_percent | All25_PSNR |
| --- | --- | --- | --- | --- | --- |
| B0 | 23.8699 | 0.7473 | 0.7111 | 34.9794 | 29.5568 |
| B1 | 26.9177 | 0.9179 | 0.8247 | 12.7572 | 29.7540 |
| M1 | 27.8167 | 0.9383 | 0.8428 | 3.7037 | 29.8499 |
| M2 | 29.2249 | 0.9631 | 0.8826 | 0.4115 | 30.2241 |

Failure percentage means MS-SSIM < 0.8 at corner (1,1). All25 PSNR is the mean of per-crop PSNR, not PSNR computed from an aggregate MSE.

## Training completion and scientific comparability

| Model | CompletedEpochs | RequestedEpochs | OptimizerSteps | TrainPositions | LR | Initialization | BestEpoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | not verifiable from available history | 300 | not available | 25 | 0.0001 | random (original pretrained reference) | not available |
| B1 | 45 | 50 | [118395] | 20 | 0.0000 | B0 | 2 |
| M1 | 50 | 50 | [131550] | 20 | 0.0000 | B0 | 2 |
| M2 | 300 | 300 | [822600] | 25 | 0.0001 | RANDOM (load_path=null) | 263 |

M2 used Adam at 1e-4 for 300 epochs, batch 20, seed 0, MSE + 0.2 L1, 320-square crops, no additional runtime augmentation, 0 um only, **random initialization**, and **all 25 training positions**. B1/M1 initialized from B0, used backbone LR 1e-5, 20 training positions, and 43,860 in-focus crops plus 8,772 other-depth crops. M1's new layers used 1e-4. B1 completed 45/50 requested epochs; M1 completed 50/50. Both selected epoch 2 (one-based) by seen20 validation loss. B0's exact original epoch/optimizer history is unavailable; its args.json alone is not completion evidence.

These are not matched architecture experiments. Initialization, total training budget, learning rates, depth mixture, positions, and checkpoint-selection populations differ. Improvements cannot be attributed solely to PSF conditioning. No matched image-only model trained from scratch for 300 epochs on M2's exact data/split was found. The five protocol held-out locations were **seen by M2 during both training and selection**, so their M2 scores are descriptive subgroup scores, not held-out generalization evidence.

## Checkpoint validation

| Model | LoggedBestLoss | RecomputedLoss | AbsoluteDifference |
| --- | --- | --- | --- |
| B1 | 0.0118 | 0.0118 | 0.0000 |
| M1 | 0.0118 | 0.0118 | 0.0000 |
| M2 | 0.0114 | 0.0114 | 0.0000 |

Selected weights strictly load. Re-evaluated raw MSE + 0.2 L1 reproduces logged selection loss; metric images are clipped only for PSNR/structural scoring. The final state in `last.pt` equals the separate epoch-300 checkpoint. Protected checkpoint, metadata, and calibration hashes are unchanged. Metadata/calibration hashes match M2's saved args.

## Paired comparisons and statistical evidence

| Comparison | Region | Mean | CI95_low | CI95_high | ImprovedSourceProportion |
| --- | --- | --- | --- | --- | --- |
| M2 - B0 | all25 | 0.6672 | 0.1348 | 1.2055 | 0.6996 |
| M2 - B0 | corner_1_1 | 5.3550 | 4.4815 | 6.1722 | 0.8148 |
| M2 - B0 | protocol_seen20 | 0.7741 | 0.2542 | 1.3124 | 0.7202 |
| M2 - B0 | protocol_holdout5 | 0.2397 | -0.3122 | 0.8099 | 0.6420 |
| M2 - B1 | all25 | 0.4701 | -0.0550 | 1.0008 | 0.6461 |
| M2 - B1 | corner_1_1 | 2.3072 | 1.5544 | 3.0099 | 0.7654 |
| M2 - B1 | protocol_seen20 | 0.4555 | -0.0792 | 0.9953 | 0.6420 |
| M2 - B1 | protocol_holdout5 | 0.5284 | -0.0039 | 1.0621 | 0.6831 |
| M2 - M1 | all25 | 0.3742 | -0.1549 | 0.9042 | 0.6296 |
| M2 - M1 | corner_1_1 | 1.4082 | 0.7153 | 2.1108 | 0.7449 |
| M2 - M1 | protocol_seen20 | 0.3108 | -0.2140 | 0.8529 | 0.6049 |
| M2 - M1 | protocol_holdout5 | 0.6279 | 0.0853 | 1.1971 | 0.6914 |
| M2 - M2_last | all25 | 0.2265 | 0.0164 | 0.4451 | 0.5514 |
| M2 - M2_last | corner_1_1 | 0.0551 | -0.3102 | 0.4290 | 0.5021 |
| M2 - M2_last | protocol_seen20 | 0.2444 | 0.0322 | 0.4630 | 0.5514 |
| M2 - M2_last | protocol_holdout5 | 0.1549 | -0.0883 | 0.4174 | 0.5514 |

For each comparator, samples are joined one-to-one by filename, source filename and position. CIs use 2,000 bootstrap resamples, seed 0. For multi-position regions, all crops from a source stay together: each bootstrap unit is that source's mean delta across the region. Median/SD in the CSV describe individual crop deltas; improved-source proportion uses source-mean deltas. A CI spanning zero does not support a positive mean effect. These CIs quantify prediction differences for this validation set and do not remove the training confounders or estimate variability across training seeds.

## Spatial consistency and worst location

| Comparison | PositionsImproved | PositionsWorse | WorstDelta_dB | BestDelta_dB |
| --- | --- | --- | --- | --- |
| M2 - B1 | 22 | 3 | -0.2398 | 2.3072 |
| M2 - M1 | 21 | 4 | -0.2936 | 1.4082 |

Worst M2 location by mean PSNR:

| GridRow | GridColumn | PSNR | MS_SSIM |
| --- | --- | --- | --- |
| 1 | 1 | 29.2249 | 0.9631 |

`per_position_metrics.csv` records every location and deltas against B0/B1/M1. Region masks are imported directly from the shared evaluator: center, inner8, outer16, corners4, edges12, all25. Protocol seen20 and holdout5 are additional fixed labels, with no post-hoc regrouping. `regional_metrics.csv` also records MS-SSIM, SSIM, PSNR gain over input and failure rates.

## PSF-conditioning ablation

| Ablation | Region | N | PSNR | MS_SSIM |
| --- | --- | --- | --- | --- |
| constant | all25 | 6075 | 27.5532 | 0.9238 |
| constant | corner_1_1 | 243 | 22.5414 | 0.6749 |
| correct | all25 | 6075 | 30.2241 | 0.9742 |
| correct | corner_1_1 | 243 | 29.2249 | 0.9631 |
| shuffled | all25 | 6075 | 27.4277 | 0.9193 |
| shuffled | corner_1_1 | 243 | 24.3566 | 0.7529 |

Paired correct-conditioning advantage in dB:

| Comparison | Region | MeanPSNR | CI95_low | CI95_high |
| --- | --- | --- | --- | --- |
| correct - shuffled | all25 | 2.7964 | 2.5106 | 3.0942 |
| correct - shuffled | corner_1_1 | 4.8683 | 4.2938 | 5.4861 |
| correct - constant | all25 | 2.6709 | 2.3934 | 2.9483 |
| correct - constant | corner_1_1 | 6.6835 | 5.9680 | 7.3989 |

Shuffled conditioning is a fixed seed-0 permutation across 25 calibration positions, with no fixed points; the same wrong mapping applies to every source. Constant conditioning uses the measured center PSF (ID 13), not an averaged or fabricated PSF. Measurements and trained weights are fixed. Correct-minus-wrong effects are paired by source. The JSON records the permutation. Adaptive coefficients are constant across each patch, matching the single-PSF forward simulation. The coefficient heatmaps describe changes across calibration positions, not within-patch spatial adaptation. Output sensitivity alone is not evidence of useful conditioning; correct-conditioning advantage is evaluated separately.

## Best versus final and learning curves

| Model | Region | PSNR | MS_SSIM | SSIM |
| --- | --- | --- | --- | --- |
| M2 | all25 | 30.2241 | 0.9742 | 0.9067 |
| M2 | corner_1_1 | 29.2249 | 0.9631 | 0.8826 |
| M2_last | all25 | 29.9976 | 0.9741 | 0.9069 |
| M2_last | corner_1_1 | 29.1698 | 0.9635 | 0.8829 |

The selected checkpoint is epoch 263; final epoch 300 has logged train loss 0.004587, validation loss 0.011965, and train/validation PSNR 36.875/29.998 dB. The train/validation gap indicates a generalization gap, but a single run does not establish its cause. Curves show the full M2 history. B1/M1 curves are not overlaid because the training and selection data differ. No resume is recorded in the saved configuration; additional undocumented interruptions cannot be ruled out solely from args.json.

## Qualitative comparisons

Five galleries use fixed metric-based selection: corner delta versus B1 at 50th, 90th and 10th percentiles; median-delta center (3,3); median-delta protocol-held-out position (1,3). A lower-quantile case is not automatically a negative effect if all deltas are positive. Selection filenames are saved in `gallery_selection.json`. Ground truth/input/all four outputs use the same [0,1] display scale; absolute-error maps use [0,0.3] for all models/cases. Each reconstruction is annotated with PSNR and MS-SSIM.

## Computational cost

| Model | Parameters | Device | GPU | Input | Precision | Warmup | Repeats | Scope | Conditioning | Status | Median_ms | FPS | Peak_GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 1608481 | cuda:0 | NVIDIA GeForce RTX 4090 | 1x1x3072x3072 | float32 | 3 | 10 | network forward incl condition encoder; excludes I/O and condition construction | none | ok | 209.0928 | 4.7826 | 3.4241 |
| B1 | 1608481 | cuda:0 | NVIDIA GeForce RTX 4090 | 1x1x3072x3072 | float32 | 3 | 10 | network forward incl condition encoder; excludes I/O and condition construction | none | ok | 208.6875 | 4.7919 | 3.4241 |
| M1 | 1696545 | cuda:0 | NVIDIA GeForce RTX 4090 | 1x1x3072x3072 | float32 | 3 | 10 | network forward incl condition encoder; excludes I/O and condition construction | constant center-PSF context: execution benchmark only; full-FOV affine not available | ok | 221.6158 | 4.5123 | 3.9869 |
| M2 | 1618646 | cuda:0 | NVIDIA GeForce RTX 4090 | 1x1x3072x3072 | float32 | 3 | 10 | network forward incl condition encoder; excludes I/O and condition construction | constant center-PSF context: execution benchmark only; full-FOV affine not available | ok | 214.0962 | 4.6708 | 3.4245 |

All measurements use physical GPU 0 (RTX 4090), FP32, batch 1, 3072-square tensors, three warm-ups and ten CUDA-synchronized repeats. GPU 0 also drives the display, so latency is subject to display/system activity. Peak memory is reset after warm-up. Network timing includes the conditioning encoder and adaptive mixing but excludes image loading and construction of context tensors. M1/M2 use **constant center-position/center-PSF context** for this execution benchmark, since no verified full-frame image-to-sensor affine was supplied. Thus this is not a full spatial-field-context benchmark and cannot establish whole-FOV restoration or its complete conditioning overhead. OOM/unsupported numbers are not extrapolated.

## Limitations and interpretation

- The shared validation split is used both for checkpoint selection and final reporting; there is no independent test set.
- M2 has no fine-tuning held-out positions. B0 previously encountered all PSFs, but that does not excuse M2's direct exposure of the five designated holdouts.
- M2's own historical SSIM log uses a different training metric implementation; headline SSIM/MS-SSIM here are freshly recomputed with the shared evaluator for all models.
- Existing single-PSF patch simulations do not validate spatially varying full-FOV optical restoration. Constant patch coordinates label a selected PSF and do not define sensor coordinates for individual source-image pixels.
- Training differences prevent an architecture-only claim. Results are one seed; bootstrap CIs reflect validation sources, not training-run reproducibility.
- Other saved M1 variants (frozen/jitter/mix50) exist. This primary analysis uses the standard `runs/m1` and `runs/b1` pair specified in the shared protocol, without choosing a variant post hoc to favor a result.
- No models were retrained and no existing code, weights or data were changed. Evidence does not identify a unique cause for any regression; alignment, optimization, depth mix and conditioning effectiveness remain hypotheses unless directly tested.

## Files

The directory contains training audit, per-crop predictions/metrics (CSV), per-position/regional summaries, paired CIs, ablation metrics and permutation, coefficient values, runtime measurements, checkpoint/hash verification, and PNG/PDF figures. `evaluate_results.py` reproduces inference/figures; `write_report.py` assembles this report. All original checkpoints and datasets remain in their original locations.
