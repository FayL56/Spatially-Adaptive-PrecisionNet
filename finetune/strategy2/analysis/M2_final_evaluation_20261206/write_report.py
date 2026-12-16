"""Build the review from saved, paired inference outputs; no training."""
import os
import sys
from pathlib import Path
DLL=Path(sys.executable).parent/'Library/bin'
DLL_HANDLE=os.add_dll_directory(str(DLL)) if DLL.is_dir() else None
import json
import hashlib
import numpy as np
import pandas as pd
import torch  # Initialize this environment's shared numerical DLL dependencies.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
ROOT=next(p for p in OUT.parents if (p/'ELEC576_project/finetune/strategy2').is_dir())
RUN=ROOT/'ELEC576_project/finetune/strategy2/saved_data/method2_adaptive_new'


def table(df):
    def fmt(v):
        if isinstance(v,(float,np.floating)):return '%.4f'%v
        return str(v).replace('|','/').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(df.columns)+' |','| '+' | '.join(['---']*len(df.columns))+' |']+
                     ['| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)])


reg=pd.read_csv(OUT/'regional_metrics.csv')
comp=pd.read_csv(OUT/'paired_model_comparisons.csv')
audit=pd.read_csv(OUT/'model_training_comparison.csv')
runtime=pd.read_csv(OUT/'runtime_comparison.csv')
abl=pd.read_csv(OUT/'psf_conditioning_ablation.csv')
ablpair=pd.read_csv(OUT/'paired_psf_ablation.csv')
pos=pd.read_csv(OUT/'per_position_metrics.csv')
history=pd.read_csv(RUN/'history.csv')
best=history.loc[history.val_loss.idxmin()]
corner=reg[(reg.Region=='corner_1_1')&(reg.Model!='M2_last')]
overall=reg[(reg.Region=='all25')&(reg.Model!='M2_last')]
headline=corner[['Model','PSNR','MS_SSIM','SSIM','FailureRate_MS_SSIM_lt_08']].copy()
headline['FailureRate_percent']=100*headline.pop('FailureRate_MS_SSIM_lt_08')
headline=headline.merge(overall[['Model','PSNR']].rename(columns={'PSNR':'All25_PSNR'}),on='Model')
paired=comp[(comp.Region.isin(['corner_1_1','all25','protocol_seen20','protocol_holdout5']))&(comp.Metric=='PSNR')]
corner_pairs=paired[(paired.Region=='corner_1_1')&paired.Comparison.isin(['M2 - B1','M2 - M1'])]

# Verify that saved selected checkpoints reproduce logged selection losses.
selection=[]
for label in ['B1','M1','M2']:
    f=pd.read_csv(OUT/('per_crop_'+label+'_correct.csv'))
    if label=='M2': expected=float(best.val_loss)
    else:
        hist=pd.read_csv(ROOT/('ELEC576_project/finetune/ELEC576/runs/'+label.lower()+'/history.csv'))
        expected=float(hist[hist.epoch>=0].val_loss.min())
        held=np.array([(int(r),int(c)) in {(1,3),(3,1),(2,5),(5,2),(4,4)} for r,c in zip(f.GridRow,f.GridColumn)])
        f=f[~held]
    observed=f.RawLoss.mean()
    selection.append(dict(Model=label,LoggedBestLoss=expected,RecomputedLoss=observed,AbsoluteDifference=abs(expected-observed)))
    assert abs(expected-observed)<2e-6,(label,expected,observed)
pd.DataFrame(selection).to_csv(OUT/'checkpoint_selection_verification.csv',index=False)
for path,h in json.loads((OUT/'protected_hashes_before.json').read_text()).items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h

# Quantitative ablation and compute figures accompany the CSVs.
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,metric in zip(axes,['PSNR','MS_SSIM']):
    regions=['corner_1_1','all25'];x=np.arange(2)
    for i,name in enumerate(['correct','shuffled','constant']):
        vals=[abl[(abl.Ablation==name)&(abl.Region==r)][metric].iloc[0] for r in regions]
        ax.bar(x+(i-1)*.23,vals,width=.23,label=name)
    ax.set_xticks(x,regions);ax.set_ylabel('PSNR (dB)' if metric=='PSNR' else 'MS-SSIM');ax.legend()
fig.suptitle('Fixed trained M2 and measurements; only conditioning changes')
for ext in ['png','pdf']:fig.savefig(OUT/('psf_conditioning_ablation.'+ext),dpi=220,bbox_inches='tight')
plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
for ax,metric,title in zip(axes,['Parameters','Median_ms','Peak_GiB'],['Parameters','3072-square latency (ms)','Peak allocated GPU memory (GiB)']):
    if metric in runtime:
        ax.bar(runtime.Model,runtime[metric]);ax.set_title(title)
    else:ax.text(.5,.5,'Unavailable / OOM',ha='center')
fig.suptitle('RTX 4090 GPU 0, FP32, batch 1; constant context execution benchmark')
for ext in ['png','pdf']:fig.savefig(OUT/('computational_efficiency.'+ext),dpi=220,bbox_inches='tight')
plt.close(fig)

m2=corner[corner.Model=='M2'].iloc[0]
if (corner_pairs.CI95_high<0).all():
    classification='NO DEMONSTRATED IMPROVEMENT'
    verdict='M2 is worse than both shared fine-tuned comparators at the primary target corner under the shared evaluation.'
else:
    classification='INCONCLUSIVE'
    verdict='Observed reconstruction differences are measurable, but this run does not isolate the effect of the M2 architecture because training protocols differ.'

worst=pos[(pos.Model=='M2')].sort_values('PSNR').head(1)
regression=[]
for comparator in ['B1','M1']:
    values=pos[pos.Model=='M2']['DeltaPSNR_vs_'+comparator]
    regression.append(dict(Comparison='M2 - '+comparator,PositionsImproved=int((values>0).sum()),PositionsWorse=int((values<0).sum()),WorstDelta_dB=values.min(),BestDelta_dB=values.max()))

text='''# M2 results analysis

## Assessment

**Classification: {classification}.** {verdict}

M2 completed **300/300 epochs and 822,600 optimizer steps**. Its saved selected checkpoint is epoch **{bestepoch}**, selected using validation loss over **all 25 positions**. The final epoch is 300. This assessment evaluates the selected checkpoint without selecting a new one based on corner scores.

The user-supplied `finetune/saved_data/finetuned_20261030_probe3/model.pt` is called **B0** in the common protocol, even though its directory name includes “finetuned.” **B1** is the separate Strategy 1 fine-tuned control in `ELEC576_project/finetune/ELEC576/runs/b1/`.

## Main results: identical 6,075 validation pairs

Each model receives the same 243 validation sources at all 25 PSF positions. Ground truth/capture files, uint8/255 scaling, output clipping to [0,1], zero border, and depth 0 are identical. PSNR and the `pytorch_msssim` MS-SSIM/SSIM implementations follow `eval_baseline2.py`. The B0 corner result reproduces the historical reference (23.87 dB, 0.747 MS-SSIM), an independent check of this evaluation pipeline.

{headline}

Failure percentage means MS-SSIM < 0.8 at corner (1,1). All25 PSNR is the mean of per-crop PSNR, not PSNR computed from an aggregate MSE.

## Training completion and scientific comparability

{audit_table}

M2 used Adam at 1e-4 for 300 epochs, batch 20, seed 0, MSE + 0.2 L1, 320-square crops, no additional runtime augmentation, 0 um only, **random initialization**, and **all 25 training positions**. B1/M1 initialized from B0, used backbone LR 1e-5, 20 training positions, and 43,860 in-focus crops plus 8,772 other-depth crops. M1's new layers used 1e-4. B1 completed 45/50 requested epochs; M1 completed 50/50. Both selected epoch 2 (one-based) by seen20 validation loss. B0's exact original epoch/optimizer history is unavailable; its args.json alone is not completion evidence.

These are not matched architecture experiments. Initialization, total training budget, learning rates, depth mixture, positions, and checkpoint-selection populations differ. Improvements cannot be attributed solely to PSF conditioning. No matched image-only model trained from scratch for 300 epochs on M2's exact data/split was found. The five protocol held-out locations were **seen by M2 during both training and selection**, so their M2 scores are descriptive subgroup scores, not held-out generalization evidence.

## Checkpoint validation

{selection_table}

Selected weights strictly load. Re-evaluated raw MSE + 0.2 L1 reproduces logged selection loss; metric images are clipped only for PSNR/structural scoring. The final state in `last.pt` equals the separate epoch-300 checkpoint. Protected checkpoint, metadata, and calibration hashes are unchanged. Metadata/calibration hashes match M2's saved args.

## Paired comparisons and statistical evidence

{paired_table}

For each comparator, samples are joined one-to-one by filename, source filename and position. CIs use 2,000 bootstrap resamples, seed 0. For multi-position regions, all crops from a source stay together: each bootstrap unit is that source's mean delta across the region. Median/SD in the CSV describe individual crop deltas; improved-source proportion uses source-mean deltas. A CI spanning zero does not support a positive mean effect. These CIs quantify prediction differences for this validation set and do not remove the training confounders or estimate variability across training seeds.

## Spatial consistency and worst location

{regression_table}

Worst M2 location by mean PSNR:

{worst_table}

`per_position_metrics.csv` records every location and deltas against B0/B1/M1. Region masks are imported directly from the shared evaluator: center, inner8, outer16, corners4, edges12, all25. Protocol seen20 and holdout5 are additional fixed labels, with no post-hoc regrouping. `regional_metrics.csv` also records MS-SSIM, SSIM, PSNR gain over input and failure rates.

## PSF-conditioning ablation

{ablation_table}

Paired correct-conditioning advantage in dB:

{ablation_paired_table}

Shuffled conditioning is a fixed seed-0 permutation across 25 calibration positions, with no fixed points; the same wrong mapping applies to every source. Constant conditioning uses the measured center PSF (ID 13), not an averaged or fabricated PSF. Measurements and trained weights are fixed. Correct-minus-wrong effects are paired by source. The JSON records the permutation. Adaptive coefficients are constant across each patch, matching the single-PSF forward simulation. The coefficient heatmaps describe changes across calibration positions, not within-patch spatial adaptation. Output sensitivity alone is not evidence of useful conditioning; correct-conditioning advantage is evaluated separately.

## Best versus final and learning curves

{best_last_table}

The selected checkpoint is epoch {bestepoch}; final epoch 300 has logged train loss {trainloss:.6f}, validation loss {valloss:.6f}, and train/validation PSNR {trainpsnr:.3f}/{valpsnr:.3f} dB. The train/validation gap indicates a generalization gap, but a single run does not establish its cause. Curves show the full M2 history. B1/M1 curves are not overlaid because the training and selection data differ. No resume is recorded in the saved configuration; additional undocumented interruptions cannot be ruled out solely from args.json.

## Qualitative comparisons

Five galleries use fixed metric-based selection: corner delta versus B1 at 50th, 90th and 10th percentiles; median-delta center (3,3); median-delta protocol-held-out position (1,3). A lower-quantile case is not automatically a negative effect if all deltas are positive. Selection filenames are saved in `gallery_selection.json`. Ground truth/input/all four outputs use the same [0,1] display scale; absolute-error maps use [0,0.3] for all models/cases. Each reconstruction is annotated with PSNR and MS-SSIM.

## Computational cost

{runtime_table}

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
'''.format(classification=classification,verdict=verdict,bestepoch=int(best.epoch),headline=table(headline),
 audit_table=table(audit[['Model','CompletedEpochs','RequestedEpochs','OptimizerSteps','TrainPositions','LR','Initialization','BestEpoch']]),
 selection_table=table(pd.DataFrame(selection)),
 paired_table=table(paired[['Comparison','Region','Mean','CI95_low','CI95_high','ImprovedSourceProportion']]),
 regression_table=table(pd.DataFrame(regression)),worst_table=table(worst[['GridRow','GridColumn','PSNR','MS_SSIM']]),
 ablation_table=table(abl[abl.Region.isin(['corner_1_1','all25'])]),
 ablation_paired_table=table(ablpair[ablpair.Region.isin(['corner_1_1','all25'])]),
 best_last_table=table(reg[reg.Model.isin(['M2','M2_last'])&reg.Region.isin(['all25','corner_1_1'])][['Model','Region','PSNR','MS_SSIM','SSIM']]),
 trainloss=history.iloc[-1].train_loss,valloss=history.iloc[-1].val_loss,trainpsnr=history.iloc[-1].train_psnr,valpsnr=history.iloc[-1].val_psnr,
 runtime_table=table(runtime))
(OUT/'M2_RESULTS_ANALYSIS.md').write_text(text,encoding='utf-8')
print(classification,verdict)
print(headline.to_string(index=False))
print(corner_pairs[['Comparison','Mean','CI95_low','CI95_high','ImprovedSourceProportion']].to_string(index=False))
print('Checkpoint selection losses verified; protected files unchanged. Report:',OUT/'M2_RESULTS_ANALYSIS.md')
