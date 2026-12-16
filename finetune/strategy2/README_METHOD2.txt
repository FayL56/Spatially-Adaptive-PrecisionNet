PRECISIONNET METHOD 2: PSF-CONDITIONED SPATIALLY ADAPTIVE CONVOLUTION

STATUS AND SCOPE
This is the smallest working Method 2 implementation. No phase-mask parameters,
optical optimization, forward/adjoint unrolling, or data-consistency iterations
were added. Only digital reconstruction parameters are trained. Full training
has not been launched. Synthetic examples and two-batch real-data smoke tests
are execution checks, not evidence of improved peripheral image quality.

The user selected the existing 320 x 320 in-focus dataset for this first test.
The network also runs at 368 x 480; the loader rejects a shape mismatch rather
than resizing existing PNGs. A future 368 x 480 experiment needs separately
generated, consistently paired data and revalidation of its optical sampling.

1. EXISTING CODE AND EXECUTION FLOW (INSPECTED BEFORE MODIFICATION)

Root: PV_v2/ELEC576_project/finetune/strategy2
  models/resunet_vb2.py: PrecisionNet backbone, class ResUnet_VB.
  models/ensemble.py: MyEnsemble wrapper with unet_model.* checkpoint keys.
  models/dataset.py: PNG pair loader, float32 / 255.
  models/loss_L1L2.py: baseline weighted MSE/L1 plus optional legacy terms.
  training_cuda1.py: image-only training and validation, optional load_path,
                    Adam, checkpoints and validation-selected model.pt.
  models/resunet_coordconv.py: working coordinate-convolution network. Its
                    AddCoords creates IMAGE-LOCAL [-1,1] coordinate channels.
  models/dataset_coord.py: legacy MAT measurement/coordinate loader; it is
                    not directly compatible with the current PNG metadata.
  helper.py and RunRecon/Recon_folderRun notebooks: construct/load the backbone,
                    select/crop/pad experimental measurements, run inference.
                    Some older notebooks apply per-image min/max normalization.
                    New evaluation uses fixed [0,1] scaling instead.

Backbone:
  7 x 7 input convolution -> four residual encoder stages (three 2x reductions)
  -> mid_block -> Pyramid Pooling Module (bins 1,2,3,6) + residual fusion
  -> four residual decoder stages with matching skip concatenations
  -> final full-resolution residual block and 1 x 1 output convolution.
  Residual blocks use weight-standardized 3 x 3 convolutions, GroupNorm, SiLU.
  The original backbone/skip/PPM behavior is unchanged in baseline mode.

Optical/calibration path:
  forwardModel/calib/prepare_real_psfs_center.m subtracts background, searches
  each 5 x 5 field position, peak-centers 320 x 320 PSFs, removes residual border
  background, clips negatives, and peak-normalizes each PSF. It saves PSF stacks
  and center_diagnostics.csv with detected sensor coordinates. Existing crops
  have their optical peak at MATLAB (160,160), zero-based (159,159).
  mat_0um.mat contains all 25 measured in-focus PSFs, explicit position_id,
  center_x and center_y. Its arrays were checked against the in-focus slices
  of all 25 original stacks: maximum absolute difference was zero.

  forwardModel/calib/generate_training_data.m chooses ONE PSF for an entire
  source image. It applies the existing random source crop, resizes to 640 x 640,
  randomly flips the SOURCE, performs conv2(psf_pad, image, 'same'), normalizes
  the measurement by its maximum, adds the existing split/source-dependent
  Gaussian noise, clips to [0,1], then saves the central 320 x 320 pair.
  Every tenth source is validation at ALL spatial PSF positions.

  This is A: a patchwise shift-invariant forward model, NOT a genuinely
  space-variant whole-FOV measurement model. The generator was NOT changed.

Current in-focus metadata: 60,900 pairs, 54,825 training and 6,075 validation,
25 PSF positions, depth 0 only, 2,436 source images. Source sets are disjoint.
Metadata supplies a selected PSF identity and its detected sensor X/Y. It does
NOT supply an image-pixel-to-real-sensor crop map for these artificial source
patches. Their internal pixels must not be assigned invented sensor locations.

2. ARCHITECTURE CHANGE

One PSFAdaptiveConv module operates on 128-channel low-resolution features.
Default placement: bottleneck after mid_block and before PPM. Other available
placements: post_ppm, decoder_low (after the first low-resolution decoder block,
before its upsampling). There is only ONE adaptive block in each experiment.

  PSF (unit energy) -> area sampling to 64 x 64 -> energy normalization
  -> log1p(PSF * 64^2) -> small two-convolution CNN -> 16-D PSF feature
  -> optional sensor-space interpolation of encoded features
  -> 1 x 1 projection -> K-way softmax coefficient map.

For each channel, K learned depthwise 3 x 3 kernels produce K feature maps.
Their outputs are combined spatially:
  mixed(x,y) = sum_k a_k(x,y) (B_k * features)(x,y)
  output = features + gate * optional_pointwise(mixed).
No dense per-pixel C_out x C_in kernel tensor is generated. Coefficients are
shared across channels; each channel has its own K depthwise basis kernels.
Optional pointwise mixing is disabled initially.

The scalar gate starts at zero, giving EXACT original-baseline behavior when
backbone weights match. The gate receives gradients on the first step. Basis
kernels and the PSF encoder receive loss gradients once that gate moves from
zero; the sanity test verifies this explicitly. PSF-dependent coefficients
already differ before the gate opens. The unchanged backbone is initialized
first, so equal seeds give identical starting baseline/adaptive backbone weights.

Default K=4 adds 10,165 parameters: baseline 1,608,481; adaptive 1,618,646.
K=8, PSF feature width, PSF encoder sampling size, placement, and optional
pointwise mixing are configurable. Coordinates query an optical field; they
are NOT the sole input to the mixing-coefficient generator.

3. SPATIAL MAPPING AND PSF HANDLING

calibration_infocus.npz is a lossless portable export of the original 25
floating-point PSFs and explicit sensor coordinates/grid labels. It contains
no training images or model weights. The export preserves original PSF arrays
and alignment; runtime conditioning clips negatives and normalizes energy.
PSFs are fixed data, not trainable optical parameters. This shape normalization
does not change the existing generator or establish absolute optical throughput.

Runtime training needs NumPy, torch, Pillow, einops and matplotlib. SciPy is only
needed to regenerate the portable export from MATLAB. A SciPy DLL/import issue
was found in the existing finetune environment, so the provided verified export
avoids that dependency during training, evaluation and inference.

For existing PNG pairs, context contains the selected PSF and the coefficient
map is CONSTANT across that patch, matching its one-PSF forward simulation.
Source flips already occurred before convolution; the selected PSF is not
flipped again. No additional runtime crop, resize, rotation, flip or noise is
introduced. Optical PSF alignment is preserved rather than re-estimated.

For known whole-field geometry, context interpolates encoded PSF features using
inverse squared SENSOR distance (all available calibration points), exact at
each measured point. These are smooth interpolation features, not a claim that
interpolated PSFs are newly measured ground truth. Default queries outside the
measured convex hull raise an error. Explicit --outside nearest is available.

Pixel-to-sensor mapping must be provided as a finite 2 x 3 affine:
  [sensor_X, sensor_Y]^T = [[a00,a01,x0],[a10,a11,y0]] [u,v,1]^T
u/v are zero-based input pixel centers; sensor X/Y use MATLAB-1-based pixels.
For unresized, unrotated sensor crops, x0/y0 are the original sensor coordinates
of the top-left pixel, a00=a11=1, a01=a10=0. After known resampling use the correct
sensor step; negative steps/other affine entries encode known flips/rotations.
Feature cell centers use ((j+0.5)*W/W_feature-0.5) before applying that affine.
Do not infer object-space distances, magnification or sensor origin from a PSF ID.

4. FILE CHANGES

MODIFY training_cuda1.py: keep the existing entry point and primary flags;
  unify baseline/adaptive/coordconv training, robust metadata pairing, fixed
  preprocessing, source/position holdouts, validation, checkpoints and resume.
MODIFY models/resunet_vb2.py: optional single adaptive block; original backbone
  layers/parameter names remain. Baseline has no new state-dict tensor keys.
ADD models/psf_adaptive.py: CNN encoder, feature interpolation and basis mixing.
ADD psf_calibration.py: measured PSFs, coordinate validation, sensor grids,
  explicit out-of-calibration behavior and interpolation.
ADD export_psf_calibration.py and calibration_infocus.npz: lossless export.
ADD method2_data.py: PNG/metadata/split/depth/position/coordinate validation.
ADD method2_model.py: unchanged ensemble key prefix and compatible weight loading.
ADD method2_metrics.py: PSNR, SSIM and shared sensor-region mask definitions.
ADD method2_evaluate.py: paired evaluation, PSF controls, regional reporting,
  output/error/crop figures, synchronized timing and parameter/memory reporting.
ADD method2_infer.py: single-PSF patch or explicitly mapped field inference.
ADD method2_sanity.py: shape, gradient, optical mapping, compatibility,
  synthetic overfit, swapped-PSF, forward-prototype and benchmark tests.
ADD plot_psf_conditioning.py: measured PSF grid and spatial coefficient plots.
ADD spatial_forward_prototype.py: separate source-dependent linear operator.
ADD requirements_method2.txt and README_METHOD2.txt.
Existing models/resunet_coordconv.py is used unchanged. Other legacy scripts,
notebooks, datasets, weights and train_strategy1.py are not edited.

Checkpoints:
  Original backbone and MyEnsemble weights load into baseline strictly.
  Loading baseline weights into adaptive mode allows missing keys ONLY under
  unet_model.psf_adapter.*. These are the new encoder/basis/coefficient/gate keys.
  Unexpected keys, missing backbone keys and tensor shape mismatches are errors.
  Raw ResUnet state dicts gain the known unet_model. prefix when needed.
  CoordConv has a three-channel first convolution, so image-only baseline
  weights are intentionally incompatible with its first layer.
  No baseline checkpoint is loaded unless --load_path is explicitly supplied.

5. INSTALL AND RUN

The desktop session can read but cannot write directly into PV_v2. The installer
is prepared separately. Run Install-PSFMethod2.ps1 from PowerShell using its full
path. It validates the bundle and current source hashes before writing, backs
up BOTH modified originals under strategy2/method2_backup_<timestamp>/, installs
the small patch, and verifies every installed hash. A changed existing file
causes a preflight stop; identical installed files are skipped on rerun.

In an activated finetune environment, from the strategy2 folder:
  conda activate finetune
  Set-Location "C:\Users\fayl\PV_V2_calib\PV_v2\ELEC576_project\finetune\strategy2"

Small architecture/mapping/overfit test (about a minute, not full training):
  python method2_sanity.py --output-dir analysis/sanity_01 --device cuda:1

Short real-data smoke test, with a NEW output directory:
  python training_cuda1.py --mode adaptive --epochs 1 --batch_size 2 --workers 0 --max-train-batches 2 --max-val-batches 2 --output-dir saved_data/smoke_adaptive_01 --device cuda:1

Primary full comparison, identical budgets and random initialization:
  python training_cuda1.py --mode baseline --epochs 300 --lr 0.0001 --batch_size 20 --output-dir saved_data/method2_baseline --device cuda:1
  python training_cuda1.py --mode adaptive --bases 4 --placement bottleneck --epochs 300 --lr 0.0001 --batch_size 20 --output-dir saved_data/method2_adaptive --device cuda:1

Optional existing image-local coordinate comparator, same other settings:
  python training_cuda1.py --mode coordconv --epochs 300 --lr 0.0001 --batch_size 20 --output-dir saved_data/method2_coordconv --device cuda:1

These commands are examples, not runs already launched. Consider the optical
simulation limitation below before interpreting a full run as FOV adaptation.

Resume the adaptive run at its last complete epoch, same data/flags:
  python training_cuda1.py --mode adaptive --epochs 300 --batch_size 20 --output-dir saved_data/method2_adaptive --resume saved_data/method2_adaptive/last.pt --device cuda:1

Resume restores optimizer, loader state and Python/NumPy/torch RNG states. It
checks metadata/calibration hashes, mode, architecture/configuration, split and
history/checkpoint agreement. --epochs may increase. Do not change LR, batch
size, loss, PSF configuration, holdouts, workers, seed or smoke-test limits in
the same run. Use a new output directory for a different experiment. CPU resume
was verified exactly; seeded GPU runs are not guaranteed bitwise identical.

Training defaults retain Adam, LR 1e-4, batch 20, 300 epochs, MSE + 0.2 L1.
The original --epochs, --lr, --batch_size, --device, --load_path,
--lambda_L1/--lambda_L2 and legacy --save_checkponts spelling are accepted.
Only MSE/L1 is enabled for this first comparison; nonzero other legacy loss
terms are rejected explicitly. Checkpoint saving must remain enabled.

Useful new controls:
  --mode baseline|adaptive|coordconv
  --bases 4|8                 --placement bottleneck|post_ppm|decoder_low
  --psf-hidden 16             --psf-size 64           --pointwise
  --data-root PATH            --calibration PATH       --image-size H W
  --output-dir PATH           --workers 1              --seed 0
  --save-every 30             --resume PATH
  --holdout-positions IDS...  --exclude-calibration IDS...

Save files: args.json, history.csv, model.pt (best seen-position validation
loss), model_noval.pt (latest weights), model_epoch_N.pt, last.pt (resume state).
Checkpoint writes use a temporary file and replacement. Existing nonempty run
folders are rejected without --resume. A crash leaving history/checkpoint
epochs inconsistent triggers a stop for inspection rather than silent overwrite.

6. PAIRED EVALUATION, TIMING AND SPATIAL GENERALIZATION

Full common validation set, after actual training:
  python method2_evaluate.py --run baseline=saved_data/method2_baseline --run adaptive=saved_data/method2_adaptive --data-root ../../forwardModel/Training_Data/ELEC576_realPSF_center_infocus_coordinate --output-dir analysis/paired_01 --device cuda:1

To include the coordinate comparator, add:
  --run coordconv=saved_data/method2_coordconv

For a fast pipeline/timing check use --max-per-position 1 --timing-repeats 20.
This samples one common validation image per PSF position (25 samples total),
not an unbiased substitute for full validation. Use 0/default for all 6,075.
Primary comparison rejects mismatched data, seeds, loss, initialization path,
holdouts, resolution, learning rate, batch size and training budgets.

All metrics use float32 /255 images and predictions clipped to [0,1]. There is
no per-image maximum/minimum normalization. Training loss uses raw predictions.
PSNR uses data_range=1, averaged per image. SSIM uses a valid 11 x 11 Gaussian
window with sigma=1.5, C1=0.01^2, C2=0.03^2 and population moments. PSNR is capped
at 120 dB by numerical epsilon for exact identity. Do not compare directly to
older notebook metrics that use a different intensity normalization.

For current patch data, FOV regions are defined by the measured PSF GRID:
  center = row3/col3; corners = four boundary row/column intersections;
  edge = remaining outer-ring positions; middle = remaining interior positions.
Each WHOLE patch is grouped by its PSF's field position. The same groups apply
to all models. Center-minus-edge PSNR uses center and edge-only means.
Saved local image center/edge/corner crops are labeled LOCAL; these are not
misrepresented as optical FOV regions. For known sensor-mapped full images,
shared nearest-calibration-cell sensor masks are available in method2_metrics
and optional --ground-truth inference metrics; SSIM map centers use the same
sensor masks after the five-pixel valid-window border is removed.

Report files: per_image_metrics.csv, regional_metrics.csv, report.json,
regional_comparison.png, examples/<filename>/GT, measurement, reconstructions,
absolute error maps, side-by-side figures and local comparison crops.
Default PSF controls keep measurement fixed and evaluate correct, cyclically
shuffled, and fixed-replacement PSFs. Interpret a small/no difference honestly;
this control alone does not prove optical generalization or better image quality.

Timing warms up, synchronizes CUDA before and after repeated forward calls,
reports parameters, ms/frame, FPS, GPU model, resolution and allocated memory.
It includes PSF encoding but excludes image I/O and interpolation-map preparation.
Incremental peak allocation is reported separately from total process allocation.
Use common hardware/resolution; timing in a shared session is approximate.
method2_sanity.py also benchmarks 320 x 320 and 368 x 480, with a separate
25-PSF spatial-field-conditioned timing entry.

Reconstruction holdout example (use SAME flag for baseline/adaptive/coordconv):
  --holdout-positions 7 13 19
These positions are excluded from reconstruction TRAINING and checkpoint
SELECTION. Evaluation still includes their validation-source images. Their PSFs
remain available as measured conditioning inputs; call this unseen reconstruction
positions, NOT unseen optical calibration.

Optical conditioning holdout example:
  --exclude-calibration 13
PSF 13 is removed from the conditioning set and its reconstruction training
samples/selection validation are also excluded. At test, only remaining PSFs are
encoded and interpolated at its known sensor location. Measurements in the
existing dataset were still generated with the true reference PSF. This is a
withheld-conditioning-calibration experiment, not an independent physical
measurement of an unknown optical system. Start with interior ID13; boundary
holdouts can place queries outside the remaining convex hull and correctly fail.

7. INFERENCE

Use the same preprocessing as training. The new entry point requires explicit
grayscale uint8 images and H/W divisible by 8; no hidden crop/pad/channel change.

One-PSF test patch:
  python method2_infer.py --run saved_data/method2_adaptive --image ../../forwardModel/Training_Data/ELEC576_realPSF_center_infocus_coordinate/val_capture_select/gt_spatial13_depth+000um_img0010.png --psf-id 13 --output analysis/recon_patch13.png --device cuda:1

Known calibrated sensor ROI (replace placeholders with VERIFIED geometry):
  python method2_infer.py --run saved_data/method2_adaptive --image YOUR_SENSOR_ROI.png --sensor-affine SX 0 X0 0 SY Y0 --output analysis/recon_roi.png --device cuda:1
No example numerical sensor origin is assigned to your real images. The affine
must correspond to the exact capture/resize/orientation. Optional --outside
nearest is explicit and records the number of outside-hull feature queries.
Optional --ground-truth REGISTERED_REFERENCE.png reports global and sensor-region
metrics. Legacy helper.load_model cannot pass the new PSF context; use this
adapter-aware entry point for adaptive checkpoints. Baseline notebooks remain
compatible with baseline checkpoint keys but must keep their preprocessing fixed.

8. FORWARD MODEL LIMITATION AND SEPARATE PROPOSAL

The architecture is spatially adaptive when its PSF FEATURE FIELD varies. Existing
training PNGs contain only one PSF per patch, so they teach PSF-dependent local
reconstruction but do not validate spatially varying whole-field reconstruction.
Do not claim full-FOV or improved peripheral performance from the smoke tests.

spatial_forward_prototype.py proposes the source-dependent linear model
  y(s) = sum_i [h_i * (w_i(u) x(u))](s),   sum_i w_i(u) = 1.
w_i labels SOURCE positions u. Blending already-convolved output images by
DETECTOR coordinates is generally a different operator. This separate prototype
uses zero-extended linear FFT convolution and an explicit PSF origin, not circular
FFT convolution. Tests verify identity/alignment for even-sized impulse kernels.
It is NOT called by the current training pipeline and produces no new dataset.

Before production data generation, independently validate object-to-sensor
mapping/magnification, measured PSF orientation and origin, sampling, throughput,
boundary conditions and radiometric/noise response. Existing peak-normalized
PSFs and per-measurement maximum normalization do not establish absolute photon
throughput. MATLAB's even padded kernel 'same' registration must also be compared
explicitly against the chosen physical origin. No new production simulation or
phase-mask change has been silently introduced.

9. VALIDATION PERFORMED

  - 25 original measured PSFs and coordinate mapping checked.
  - Baseline exactly matches untouched original network with matching weights.
  - Old baseline weights load into adaptive mode; zero gate gives exact identity.
  - All three placements and 320 x 320 / 368 x 480 shapes checked.
  - PSF changes alter coefficients; spatial maps vary across sensor positions.
  - Gate, basis and PSF encoder gradient paths checked.
  - Cropping/resizing/flipping sensor-affine alignment and outside policy checked.
  - Conditioning-calibration holdout encodes only the other 24 PSFs.
  - Two-image synthetic overfit, fixed-measurement swapped-PSF control checked.
  - Short real-data baseline/adaptive/coordconv train/validation checks completed.
  - Paired 25-position evaluation, metrics, figures, crop/error output and timing
    executed. These are smoke-test outputs, not trained-model quality evidence.
  - CPU adaptive checkpoint resume exactly matches uninterrupted weights and
    optimizer steps. GPU numeric roundoff need not be bitwise reproducible.
  - Patch inference and explicit-field inference route/metrics tested.
  - Checkpoint reload, installer rerun behavior, figure readability checked.

No long training was launched. The scientific question (whether this improves
edge/corner quality) remains open until matched full training and evaluation.
