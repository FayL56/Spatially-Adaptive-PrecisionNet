"""Plot/report saved evaluation results only. Does not run network inference."""
import argparse
from holdout_common import *
import pandas as pd
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'figures/.mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(HERE/'figures'/(name+'.'+ext),dpi=250,bbox_inches='tight')
    plt.close(fig)


def mark(ax):
    ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(5),range(1,6))
    ax.set_xlabel('Grid column');ax.set_ylabel('Grid row')
    for r,c in HOLDOUT:ax.add_patch(Rectangle((c-1.5,r-1.5),1,1,fill=False,ec='red',lw=2,ls='--'))


def markdown(frame):
    def text(v):return ('%.4f'%v if isinstance(v,(float,np.floating)) else str(v)).replace('|','/').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(frame.columns)+' |','| '+' | '.join(['---']*len(frame.columns))+' |']+
                     ['| '+' | '.join(text(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)])


def main():
    state=json.loads((HERE/'evaluation/evaluation_status.json').read_text())
    assert state['complete'] and state['fingerprint']==fingerprint()
    data=pd.read_csv(HERE/'evaluation/per_crop_metrics.csv')
    position=pd.read_csv(HERE/'evaluation/per_position_metrics.csv')
    region=pd.read_csv(HERE/'evaluation/regional_metrics.csv')
    paired=pd.read_csv(HERE/'evaluation/paired_model_comparisons.csv')
    new=position[position.Model=='M2_holdout']
    fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained')
    for ax,metric in zip(axes,['PSNR','SSIM','MS_SSIM']):
        a=new.pivot(index='GridRow',columns='GridColumn',values=metric).to_numpy()
        im=ax.imshow(a,cmap='viridis');mark(ax);ax.set_title(metric.replace('_','-'))
        for (r,c),value in np.ndenumerate(a):ax.text(c,r,('%.2f' if metric=='PSNR' else '%.3f')%value,ha='center',va='center',color='white')
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle('M2 holdout: absolute in-focus validation quality; red dashed = excluded from training')
    save(fig,'absolute_quality')
    refs=[m for m in position.Model.unique() if m not in ['M2_holdout','M2_holdout_final']]
    fig,axes=plt.subplots(2,2,figsize=(11,10),layout='constrained');grids=[]
    for label in refs[:4]:
        ref=position[position.Model==label]
        p=new.merge(ref,on=['GridRow','GridColumn'],suffixes=('_new','_ref'),validate='one_to_one')
        p['delta']=p.PSNR_new-p.PSNR_ref
        grids.append((label,p.pivot(index='GridRow',columns='GridColumn',values='delta').to_numpy()))
    limit=max([np.abs(g).max() for _,g in grids]+[.01])
    for ax,(label,g) in zip(axes.flat,grids):
        im=ax.imshow(g,cmap='RdBu_r',vmin=-limit,vmax=limit);mark(ax);ax.set_title('New M2 - '+label+' (descriptive)')
        for (r,c),value in np.ndenumerate(g):ax.text(c,r,'%+.2f'%value,ha='center',va='center')
    for ax in list(axes.flat)[len(grids):]:ax.axis('off')
    fig.colorbar(im,ax=list(axes.flat),label='PSNR difference (dB)',shrink=.6)
    save(fig,'paired_psnr_differences')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,metric in zip(axes,['PSNR','MS_SSIM']):
        for label,g in region[region.Region.isin(['seen20','heldout5'])].groupby('Model'):
            ax.plot([0,1],[g[g.Region==r][metric].iloc[0] for r in ['seen20','heldout5']],marker='o',label=label)
        ax.set_xticks([0,1],['seen20','heldout5']);ax.set_ylabel(metric);ax.legend(fontsize=7)
    save(fig,'seen_heldout_quality')
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    history=pd.read_csv(HERE/'training_log.csv');meta=json.loads((HERE/'checkpoint_metadata.json').read_text())
    ax.plot(history.epoch,history.train_loss,label='train');ax.plot(history.epoch,history.seen_val_loss,label='seen0 validation')
    ax.axvline(meta['best_epoch'],color='black',ls='--',label='selected epoch');ax.set_xlabel('Epoch');ax.set_ylabel('MSE + 0.2 L1');ax.legend()
    save(fig,'training_curves')
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    correct=data[data.Ablation=='correct'];m=correct[correct.Model=='M2_holdout']
    for ax,reg in zip(axes,['corner_1_1','seen20','heldout5']):
        for ref in ['B0','B1','M1']:
            if ref not in correct.Model.unique():continue
            p=m.merge(correct[correct.Model==ref],on=['Filename','SourceFilename','GridRow','GridColumn'],suffixes=('_new','_ref'))
            from evaluate_M2_position_holdout import regions
            f=p[regions(p)[reg]].copy();f['delta']=f.PSNR_new-f.PSNR_ref
            values=f.groupby('SourceFilename').delta.mean()
            stat=paired[(paired.Comparison=='M2_holdout - '+ref)&(paired.Metric=='PSNR')&(paired.Region==reg)].iloc[0]
            ax.hist(values,bins=24,alpha=.4,label='%s: %.2f [%.2f, %.2f]'%(ref,stat.Mean,stat.CI95_low,stat.CI95_high))
        ax.axvline(0,color='black');ax.set_title(reg);ax.set_xlabel('Source-mean PSNR delta (dB)');ax.legend(fontsize=7)
    save(fig,'paired_improvement_distributions')
    ab=pd.read_csv(HERE/'evaluation/psf_ablation.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,metric in zip(axes,['PSNR','MS_SSIM']):
        for name,g in ab.groupby('Ablation'):
            ax.plot([0,1,2],[g[g.Region==r][metric].iloc[0] for r in ['corner_1_1','seen20','heldout5']],marker='o',label=name)
        ax.set_xticks([0,1,2],['corner (1,1)','seen20','heldout5']);ax.set_ylabel(metric);ax.legend()
    save(fig,'psf_conditioning_ablation')
    coeff=pd.read_csv(HERE/'evaluation/coefficient_maps.csv')
    bases=[c for c in coeff if c.startswith('Basis')]
    fig,axes=plt.subplots(1,len(bases),figsize=(13,3.5),layout='constrained')
    for ax,b in zip(axes,bases):
        a=coeff.sort_values('PSF_ID')[b].to_numpy().reshape(5,5)
        im=ax.imshow(a,cmap='viridis',vmin=0,vmax=1);mark(ax);ax.set_title(b)
    fig.colorbar(im,ax=list(axes),label='Mixing weight');save(fig,'coefficient_maps')
    with np.load(HERE/'evaluation/gallery_arrays.npz',allow_pickle=False) as arrays:
        labels=[k for k in arrays.files if k!='filenames']
        for i,name in enumerate(arrays['filenames']):
            fig,axes=plt.subplots(2,len(labels),figsize=(3*len(labels),6),layout='constrained')
            for j,label in enumerate(labels):
                a=arrays[label][i];axes[0,j].imshow(a,cmap='gray',vmin=0,vmax=1)
                title=label
                if label not in ['ground_truth','input']:
                    value=correct[(correct.Model==label)&(correct.Filename==name)].iloc[0]
                    title+='\n%.2f dB / %.3f MS-SSIM'%(value.PSNR,value.MS_SSIM)
                axes[0,j].set_title(title,fontsize=9)
                if label!='ground_truth':axes[1,j].imshow(abs(a-arrays['ground_truth'][i]),cmap='magma',vmin=0,vmax=.3)
                for ax in axes[:,j]:ax.axis('off')
            fig.suptitle(str(name)+' | output scale [0,1]; absolute error [0,0.3]');save(fig,'gallery_%02d'%(i+1))
    selection=region[(region.Model=='M2_holdout')&region.Region.isin(['corner_1_1','corners4','center','seen20','heldout5','all25'])]
    def evidence(group):
        row=paired[(paired.Comparison=='M2_holdout - B0')&(paired.Metric=='PSNR')&(paired.Region==group)].iloc[0]
        finding='positive mean supported on these validation sources' if row.CI95_low>0 else 'no statistically supported positive mean effect'
        return '%s: mean PSNR delta vs B0 %+.3f dB, 95%% CI [%+.3f, %+.3f]; %s.'%(group,row.Mean,row.CI95_low,row.CI95_high,finding)
    finding_text='\n\n'.join(evidence(g) for g in ['corner_1_1','seen20','heldout5','all25'])
    text='''# M2 position-holdout summary

This is an independent in-focus-only experiment: 43,860 training crops from 2,193 source images at 20 positions, no augmentation; 6,075 validation crops from 243 separate source images. Five held-out positions are (1,3), (2,5), (3,1), (4,4), (5,2). Seen-only 0-um validation (4,860 crops) selected the primary checkpoint. No held-out crop influenced gradients, checkpoint selection or tuning in this workflow.

## Training and preservation

The original 164-file M2 backup is checksum-verified. Explicit prepare verifies original/backup fixed-input outputs, all measured optical mappings, zero-gate identity against a fresh random backbone, and file/source separation. Explicit smoke verifies seen-only gradients and save/reload. Original code/checkpoints/datasets remain unchanged. All new M2 parameters use the original random initialization procedure, including its zero-initialized adaptive gate. No B0 or previous M2 checkpoint initializes training. The budget is 300 epochs with Adam LR 1e-4 for all parameters. Training configuration and initialization-key reports are saved separately.

Configuration:
```json
'''+json.dumps(CFG,indent=2)+'''\n```

Completed checkpoint metadata:
```json
'''+json.dumps(meta,indent=2)+'''\n```

## In-focus results

'''+markdown(selection)+'''\n
## Paired source-image comparisons

'''+markdown(paired[(paired.Metric=='PSNR')&paired.Region.isin(['corner_1_1','seen20','heldout5','all25'])])+'''\n
Confidence intervals use 2,000 bootstrap resamples over SourceFilename with seed 0. Each multi-position source remains a single unit, using that source's mean delta across the region. CIs including zero do not support a positive mean effect. These intervals do not quantify variation across training seeds. All four corners, worst position and all metrics are present in the CSVs; galleries include lower/median/upper corner delta cases and median seen/held-out cases.

## PSF conditioning

'''+markdown(pd.read_csv(HERE/'evaluation/paired_psf_ablation.csv'))+'''\n
The same measured PSF encoder processes seen and held-out PSFs. No held-out embeddings or interpolation are used. Evaluation supplies the exact measured held-out PSF, so this is calibrated-PSF inference. The new model starts from random weights, so its weights have not inherited B0's exposure to the five held-out PSFs. Those measured PSFs are nevertheless supplied at evaluation; the claim is generalization to positions excluded from optimization, with calibration available. B0/M1 references have different exposure histories. Coefficient vectors are constant within each single-PSF simulated patch. Correct versus wrong conditioning is evaluated with fixed measurements and weights; sensitivity alone does not prove usefulness.

## Reference definitions and limitations

'''+json.dumps(json.loads((HERE/'evaluation/reference_definitions.json').read_text()),indent=2)+'''\n
The command deliberately specifies **0-um-only training**, unlike the shared main mix50 training. B1/M1 comparisons therefore remain descriptive if depth mix, epochs, jitter or parameter-group learning rates differ. This report uses lowest seen-validation-loss reference checkpoints rather than the author's curve-selected epoch44 M1; do not conflate them. Prior M2 also differs in random initialization, all25 exposure, budget and selection. Do not infer architectural superiority from mismatched runs.

Selection and reporting share the validation source images; there is no independent test set. Simulations use calibrated PSFs and can be optimistic for real captures. Pixelwise full-FOV optical restoration is not established by single-PSF patches.

## Computational cost

'''+markdown(pd.read_csv(HERE/'evaluation/runtime_comparison.csv'))+'''\n
Runtime uses 3072-square inputs, RTX 4090 GPU0 when configured, FP32, 3 warm-ups, 20 synchronized runs, cuDNN benchmark off and unchanged default TF32 settings. Context encoders are timed; image I/O and context construction are excluded. Constant center PSF/position timing is an execution check. Without a verified full-frame sensor affine, do not call it a spatial-field-conditioning benchmark or claim complete full-FOV conditioning overhead. OOM is recorded without estimates.

## Interpretation

'''+finding_text+'''\n
Judge trained-position retention, corner (1,1), the five excluded positions, correct-PSF benefit and computational overhead together. Report regressions and uncertainty. A favorable descriptive comparison against depth-mismatched references does not establish controlled architectural superiority.
'''
    (HERE/'reports/position_holdout_summary.md').write_text(text,encoding='utf-8')
    verify_protected();print('Figures and report saved inside the isolated experiment.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plot',action='store_true',required=True)
    p.parse_args();main()
