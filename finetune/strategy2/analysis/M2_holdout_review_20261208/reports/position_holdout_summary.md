# PROVISIONAL REVIEW — training was still running

Frozen checkpoint from selected epoch **297**, after **297/300** completed epochs. This is not the final 300-epoch result. Checkpoint selection used only seen-position validation loss. No weights, training configuration or active training code were modified. Runtime was not benchmarked while the GPU was shared with training.

# M2 position-holdout summary

This is an independent in-focus-only experiment: 43,860 training crops from 2,193 source images at 20 positions, no augmentation; 6,075 validation crops from 243 separate source images. Five held-out positions are (1,3), (2,5), (3,1), (4,4), (5,2). Seen-only 0-um validation (4,860 crops) selected the primary checkpoint. No held-out crop influenced gradients, checkpoint selection or tuning in this workflow.

## Training and preservation

The original 164-file M2 backup is checksum-verified. Explicit prepare verifies original/backup fixed-input outputs, all measured optical mappings, zero-gate identity against a fresh random backbone, and file/source separation. Explicit smoke verifies seen-only gradients and save/reload. Original code/checkpoints/datasets remain unchanged. All new M2 parameters use the original random initialization procedure, including its zero-initialized adaptive gate. No B0 or previous M2 checkpoint initializes training. The budget is 300 epochs with Adam LR 1e-4 for all parameters. Training configuration and initialization-key reports are saved separately.

Configuration:
```json
{
  "experiment": "M2_position_holdout_20train_5test",
  "status": "PREPARED_NOT_EXECUTED",
  "dataset_root": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\forwardModel\\Training_Data\\ELEC576_realPSF_center_infocus_coordinate",
  "metadata": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\forwardModel\\Training_Data\\ELEC576_realPSF_center_infocus_coordinate\\dataset_metadata.csv",
  "train_manifest": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\manifests\\train_infocus_20positions.csv",
  "val_manifest": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\manifests\\val_infocus.csv",
  "roots": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\manifests\\data_roots.json",
  "calibration": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\strategy2\\calibration_infocus.npz",
  "calibration_source": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\forwardModel\\calib\\processed_real_psfs_center",
  "original_run": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\strategy2\\saved_data\\method2_adaptive_new",
  "original_source": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\strategy2",
  "backup_root": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_backup_before_position_holdout",
  "holdout_grid": [
    [
      1,
      3
    ],
    [
      2,
      5
    ],
    [
      3,
      1
    ],
    [
      4,
      4
    ],
    [
      5,
      2
    ]
  ],
  "holdout_psf_ids": [
    3,
    10,
    11,
    19,
    22
  ],
  "image_size": [
    320,
    320
  ],
  "depth_um": 0,
  "batch_size": 20,
  "epochs": 300,
  "schedule": "constant",
  "optimizer": "Adam",
  "lambda_L2": 1.0,
  "lambda_L1": 0.2,
  "augmentation": "none",
  "seed": 0,
  "device": "cuda:0",
  "physical_gpu_uuid": "GPU-2c4f6018-6e07-1601-4659-63c9bdd6b0b5",
  "workers": 0,
  "save_every": 5,
  "bootstrap_resamples": 2000,
  "bootstrap_seed": 0,
  "budget_reference": "User override: match prior M2 random initialization, 300 epochs, Adam LR 1e-4 for all parameters. Keep this experiment in-focus-only with 20 training positions and five held-out positions. B0 is an evaluation reference only; do not load it for initialization.",
  "architecture": {
    "mode": "adaptive",
    "bases": 4,
    "placement": "bottleneck",
    "psf_hidden": 16,
    "psf_size": 64,
    "pointwise": false
  },
  "references": {
    "B0": {
      "checkpoint": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\finetune\\saved_data\\finetuned_20261030_probe3\\model.pt",
      "kind": "baseline",
      "description": "Shared original B0; original exposure to all 25 PSFs."
    },
    "B1": {
      "checkpoint": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\runs\\b1_mix50\\best_model.pt",
      "kind": "baseline",
      "description": "B1 mix50, lowest seen-position validation-loss checkpoint; mixed-depth training."
    },
    "M1": {
      "checkpoint": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\runs\\m1_mix50_jit\\best_model.pt",
      "kind": "m1",
      "description": "M1 mix50+jitter, lowest seen-position validation-loss checkpoint; differs from author curve-selected epoch44; mixed-depth training."
    },
    "M2_original": {
      "checkpoint": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\strategy2\\saved_data\\method2_adaptive_new\\model.pt",
      "kind": "adaptive",
      "description": "Prior M2, random initialization, all25 positions, 300 epochs; descriptive comparison only."
    }
  },
  "runtime": {
    "size": 3072,
    "warmup": 3,
    "repeats": 20,
    "cudnn_benchmark": false,
    "precision": "float32",
    "spatial_affine": null
  },
  "user_execution_constraint": "Editing only. Do not launch prepare/model checks, smoke, training or evaluation during setup.",
  "initialization": "random",
  "lr": 0.0001,
  "b0_reference_checkpoint": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\finetune\\saved_data\\finetuned_20261030_probe3\\model.pt"
}
```

Completed checkpoint metadata:
```json
{
  "epoch": 297,
  "global_steps": 651321,
  "samples_seen": 13026420,
  "best_epoch": 297,
  "best_seen_val_loss": 0.010689188372688714,
  "selection": "0 um validation Heldout=0 only",
  "best_checkpoint": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\strategy2\\analysis\\M2_holdout_review_20261208\\snapshot\\best_model.pt",
  "best_sha256": "5d988adbf777037c9b8ca1640bcd10be5ea9b4c392a6ad2892f08e2a5325b360",
  "final_checkpoint": null,
  "final_sha256": null,
  "intermediate_checkpoints": [
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_005.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_010.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_015.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_020.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_025.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_030.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_035.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_040.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_045.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_050.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_055.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_060.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_065.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_070.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_075.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_080.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_085.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_090.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_095.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_100.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_105.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_110.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_115.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_120.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_125.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_130.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_135.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_140.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_145.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_150.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_155.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_160.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_165.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_170.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_175.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_180.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_185.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_190.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_195.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_200.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_205.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_210.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_215.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_220.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_225.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_230.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_235.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_240.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_245.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_250.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_255.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_260.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_265.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_270.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_275.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_280.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_285.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_290.pt",
    "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\M2_position_holdout_20train_5test\\checkpoints\\epoch_295.pt"
  ],
  "fingerprint": "5d4eca4762ccd900c718b5febb8bcd57a56368bc6086b17368e81e17e286d181",
  "initialization": {
    "initialization": "random",
    "seed": 0,
    "checkpoint_loaded": null,
    "missing_checkpoint_keys": [],
    "unexpected_checkpoint_keys": [],
    "backbone_weights_loaded_from_B0": false,
    "resume_from_prior_M2": false,
    "zero_gate_identity_reference": "same freshly randomized backbone"
  },
  "complete": false
}
```

## In-focus results

| Model | Region | N | PSNR | MS_SSIM | SSIM | PSNRGain | FailureRate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M2_holdout | corner_1_1 | 243 | 30.0261 | 0.9641 | 0.8839 | 11.5123 | 0.0000 |
| M2_holdout | corners4 | 972 | 30.7120 | 0.9744 | 0.9075 | 11.5249 | 0.0000 |
| M2_holdout | center | 243 | 30.5561 | 0.9738 | 0.9051 | 12.2222 | 0.0000 |
| M2_holdout | seen20 | 4860 | 30.6050 | 0.9749 | 0.9076 | 11.7728 | 0.0000 |
| M2_holdout | heldout5 | 1215 | 28.9341 | 0.9510 | 0.8733 | 10.1493 | 0.0066 |
| M2_holdout | all25 | 6075 | 30.2708 | 0.9701 | 0.9008 | 11.4481 | 0.0013 |

## Paired source-image comparisons

| Comparison | Metric | Region | SourceN | Mean | Median | SD | CI95_low | CI95_high | ShareSourcesImproved | ComparisonType |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2_holdout - B0 | PSNR | corner_1_1 | 243 | 6.1563 | 6.6385 | 6.0867 | 5.3991 | 6.9042 | 0.8683 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - B0 | PSNR | seen20 | 243 | 1.1434 | 0.9669 | 4.2013 | 0.6319 | 1.6459 | 0.7078 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - B0 | PSNR | heldout5 | 243 | -1.0039 | -1.9196 | 4.8480 | -1.5853 | -0.3826 | 0.3210 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - B0 | PSNR | all25 | 243 | 0.7139 | 0.3648 | 4.1765 | 0.2188 | 1.2218 | 0.6214 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - B1 | PSNR | corner_1_1 | 243 | 2.7069 | 2.3858 | 5.0592 | 2.0527 | 3.3648 | 0.7901 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - B1 | PSNR | seen20 | 243 | 0.8616 | 0.4493 | 4.1760 | 0.3684 | 1.3641 | 0.6337 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - B1 | PSNR | heldout5 | 243 | -0.7031 | -1.7283 | 4.7350 | -1.2592 | -0.0992 | 0.3251 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - B1 | PSNR | all25 | 243 | 0.5487 | -0.0168 | 4.1877 | 0.0504 | 1.0598 | 0.4897 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - M1 | PSNR | corner_1_1 | 243 | 1.7598 | 0.9282 | 5.3886 | 1.0822 | 2.4105 | 0.6831 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - M1 | PSNR | seen20 | 243 | 0.6237 | 0.2115 | 4.2844 | 0.0926 | 1.1532 | 0.5679 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - M1 | PSNR | heldout5 | 243 | -0.6307 | -1.7217 | 4.6826 | -1.1940 | -0.0350 | 0.2922 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - M1 | PSNR | all25 | 243 | 0.3728 | -0.2346 | 4.2799 | -0.1507 | 0.9048 | 0.4198 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - M2_original | PSNR | corner_1_1 | 243 | 0.8013 | 0.0672 | 5.0537 | 0.1867 | 1.4182 | 0.5185 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - M2_original | PSNR | seen20 | 243 | 0.3693 | 0.0583 | 3.8593 | -0.0908 | 0.8607 | 0.5309 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - M2_original | PSNR | heldout5 | 243 | -1.2437 | -2.2838 | 4.4001 | -1.7850 | -0.6955 | 0.3045 | descriptive; inspect depth/budget/jitter/initialization differences |
| M2_holdout - M2_original | PSNR | all25 | 243 | 0.0467 | -0.4280 | 3.8255 | -0.4113 | 0.5386 | 0.4074 | descriptive; inspect depth/budget/jitter/initialization differences |

Confidence intervals use 2,000 bootstrap resamples over SourceFilename with seed 0. Each multi-position source remains a single unit, using that source's mean delta across the region. CIs including zero do not support a positive mean effect. These intervals do not quantify variation across training seeds. All four corners, worst position and all metrics are present in the CSVs; galleries include lower/median/upper corner delta cases and median seen/held-out cases.

## PSF conditioning

| Comparison | Region | Mean | Median | CI95_low | CI95_high | ShareSourcesImproved |
| --- | --- | --- | --- | --- | --- | --- |
| correct - constant | corner_1_1 | 7.1448 | 7.2710 | 6.4936 | 7.7739 | 0.9177 |
| correct - constant | corner_1_5 | 3.9576 | 4.1769 | 3.5082 | 4.4155 | 0.8272 |
| correct - constant | corner_5_1 | 3.4116 | 3.0201 | 2.9963 | 3.8274 | 0.8436 |
| correct - constant | corner_5_5 | 7.0778 | 7.5199 | 6.3919 | 7.7681 | 0.9053 |
| correct - constant | corners4 | 5.3980 | 5.6291 | 4.9322 | 5.8859 | 0.9506 |
| correct - constant | center | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| correct - constant | seen20 | 2.8383 | 2.6982 | 2.5487 | 3.1218 | 0.9053 |
| correct - constant | heldout5 | 1.0394 | 0.9504 | 0.8896 | 1.1916 | 0.8189 |
| correct - constant | all25 | 2.4785 | 2.4237 | 2.2291 | 2.7204 | 0.9095 |
| correct - shuffled | corner_1_1 | 5.2948 | 5.5976 | 4.6918 | 5.9150 | 0.8354 |
| correct - shuffled | corner_1_5 | 3.1361 | 3.0729 | 2.6598 | 3.6178 | 0.8354 |
| correct - shuffled | corner_5_1 | 3.1075 | 2.7821 | 2.7073 | 3.4942 | 0.8477 |
| correct - shuffled | corner_5_5 | 5.8557 | 6.1396 | 5.1958 | 6.4942 | 0.8724 |
| correct - shuffled | corners4 | 4.3485 | 4.3109 | 3.9120 | 4.7792 | 0.9177 |
| correct - shuffled | center | 0.8555 | 0.5542 | 0.6658 | 1.0466 | 0.7407 |
| correct - shuffled | seen20 | 2.9674 | 2.6384 | 2.6559 | 3.2770 | 0.9588 |
| correct - shuffled | heldout5 | 0.5297 | 0.3819 | 0.4246 | 0.6360 | 0.7613 |
| correct - shuffled | all25 | 2.4799 | 2.2497 | 2.2205 | 2.7362 | 0.9465 |

The same measured PSF encoder processes seen and held-out PSFs. No held-out embeddings or interpolation are used. Evaluation supplies the exact measured held-out PSF, so this is calibrated-PSF inference. The new model starts from random weights, so its weights have not inherited B0's exposure to the five held-out PSFs. Those measured PSFs are nevertheless supplied at evaluation; the claim is generalization to positions excluded from optimization, with calibration available. B0/M1 references have different exposure histories. Coefficient vectors are constant within each single-PSF simulated patch. Correct versus wrong conditioning is evaluated with fixed measurements and weights; sensitivity alone does not prove usefulness.

## Reference definitions and limitations

{
  "M2_holdout": {
    "kind": "adaptive",
    "checkpoint": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\strategy2\\analysis\\M2_holdout_review_20261208\\snapshot\\best_model.pt",
    "description": "Frozen best-so-far epoch 297; completed 297/300; selected only on seen0 loss; provisional=True"
  },
  "B0": {
    "checkpoint": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\finetune\\saved_data\\finetuned_20261030_probe3\\model.pt",
    "kind": "baseline",
    "description": "Shared original B0; original exposure to all 25 PSFs."
  },
  "B1": {
    "checkpoint": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\runs\\b1_mix50\\best_model.pt",
    "kind": "baseline",
    "description": "B1 mix50, lowest seen-position validation-loss checkpoint; mixed-depth training."
  },
  "M1": {
    "checkpoint": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\ELEC576\\runs\\m1_mix50_jit\\best_model.pt",
    "kind": "m1",
    "description": "M1 mix50+jitter, lowest seen-position validation-loss checkpoint; differs from author curve-selected epoch44; mixed-depth training."
  },
  "M2_original": {
    "checkpoint": "C:\\Users\\fayl\\PV_V2_calib\\PV_v2\\ELEC576_project\\finetune\\strategy2\\saved_data\\method2_adaptive_new\\model.pt",
    "kind": "adaptive",
    "description": "Prior M2, random initialization, all25 positions, 300 epochs; descriptive comparison only."
  }
}

The command deliberately specifies **0-um-only training**, unlike the shared main mix50 training. B1/M1 comparisons therefore remain descriptive if depth mix, epochs, jitter or parameter-group learning rates differ. This report uses lowest seen-validation-loss reference checkpoints rather than the author's curve-selected epoch44 M1; do not conflate them. Prior M2 also differs in random initialization, all25 exposure, budget and selection. Do not infer architectural superiority from mismatched runs.

Selection and reporting share the validation source images; there is no independent test set. Simulations use calibrated PSFs and can be optimistic for real captures. Pixelwise full-FOV optical restoration is not established by single-PSF patches.

## Computational cost

| Model | Parameters | Status |
| --- | --- | --- |
| M2_holdout | 1618646 | Not benchmarked: live training on GPU0; avoid confounded timing |
| B0 | 1608481 | Not benchmarked: live training on GPU0; avoid confounded timing |
| B1 | 1608481 | Not benchmarked: live training on GPU0; avoid confounded timing |
| M1 | 1696545 | Not benchmarked: live training on GPU0; avoid confounded timing |
| M2_original | 1618646 | Not benchmarked: live training on GPU0; avoid confounded timing |

Runtime uses 3072-square inputs, RTX 4090 GPU0 when configured, FP32, 3 warm-ups, 20 synchronized runs, cuDNN benchmark off and unchanged default TF32 settings. Context encoders are timed; image I/O and context construction are excluded. Constant center PSF/position timing is an execution check. Without a verified full-frame sensor affine, do not call it a spatial-field-conditioning benchmark or claim complete full-FOV conditioning overhead. OOM is recorded without estimates.

## Interpretation

corner_1_1: mean PSNR delta vs B0 +6.156 dB, 95% CI [+5.399, +6.904]; positive mean supported on these validation sources.

seen20: mean PSNR delta vs B0 +1.143 dB, 95% CI [+0.632, +1.646]; positive mean supported on these validation sources.

heldout5: mean PSNR delta vs B0 -1.004 dB, 95% CI [-1.585, -0.383]; no statistically supported positive mean effect.

all25: mean PSNR delta vs B0 +0.714 dB, 95% CI [+0.219, +1.222]; positive mean supported on these validation sources.

Judge trained-position retention, corner (1,1), the five excluded positions, correct-PSF benefit and computational overhead together. Report regressions and uncertainty. A favorable descriptive comparison against depth-mismatched references does not establish controlled architectural superiority.
