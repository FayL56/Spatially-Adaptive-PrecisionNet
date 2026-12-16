"""Absolute M2 quality heatmaps from existing scores; no model execution."""
import os
import sys
from pathlib import Path
import math

dll = Path(sys.executable).parent/'Library/bin'
dll_handle = os.add_dll_directory(str(dll)) if dll.is_dir() else None
import numpy as np
import pandas as pd
import torch  # Load the existing environment's shared numerical DLLs.

HERE = Path(__file__).resolve().parent
OUT = HERE/'M2_absolute_metrics'
OUT.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(HERE/'.mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

crop = pd.read_csv(HERE/'per_crop_M2_correct.csv')
assert set(crop.Model) == {'M2'} and set(crop.Ablation) == {'correct'}
assert len(crop) == 6075 and crop.SourceFilename.nunique() == 243
assert not crop.duplicated(['Filename']).any()
metrics = ['PSNR','SSIM','MS_SSIM']
position = crop.groupby(['GridRow','GridColumn'],as_index=False).agg(
    N=('Filename','size'),PSNR=('PSNR','mean'),SSIM=('SSIM','mean'),MS_SSIM=('MS_SSIM','mean'))
assert len(position) == 25 and (position.N == 243).all()
prior = pd.read_csv(HERE/'per_position_metrics.csv').query("Model == 'M2'")
check = position.merge(prior,on=['GridRow','GridColumn'],suffixes=('_new','_old'),validate='one_to_one')
for metric in metrics:
    assert np.allclose(check[metric+'_new'],check[metric+'_old'],atol=1e-10,rtol=0)
position.to_csv(OUT/'M2_absolute_per_position_metrics.csv',index=False)
pd.DataFrame([dict(Model='M2',N=len(crop),**{m:crop[m].mean() for m in metrics})]).to_csv(
    OUT/'M2_absolute_overall_metrics.csv',index=False)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42})


def panel(fig,ax,metric):
    grid = position.pivot(index='GridRow',columns='GridColumn',values=metric).reindex(
        index=range(1,6),columns=range(1,6)).to_numpy()
    label = {'PSNR':'PSNR (dB)','SSIM':'SSIM','MS_SSIM':'MS-SSIM'}[metric]
    step = .5 if metric == 'PSNR' else .005
    lower, upper = math.floor(grid.min()/step)*step, math.ceil(grid.max()/step)*step
    im = ax.imshow(grid,cmap='viridis',vmin=lower,vmax=upper,origin='upper')
    ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(5),range(1,6))
    ax.set_xlabel('Grid column');ax.set_ylabel('Grid row')
    ax.set_xticks(np.arange(-.5,5,1),minor=True);ax.set_yticks(np.arange(-.5,5,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=1.3);ax.tick_params(which='minor',length=0)
    fmt = '.2f' if metric == 'PSNR' else '.3f'
    for (r,c),value in np.ndenumerate(grid):
        brightness = (value-lower)/(upper-lower)
        ax.text(c,r,format(value,fmt),ha='center',va='center',fontsize=11,
                color='black' if brightness > .65 else 'white',fontweight='medium')
    ax.add_patch(Rectangle((-.5,-.5),1,1,fill=False,edgecolor='black',linewidth=2.2))
    ax.set_title('M2 '+label+'\nOverall mean: '+format(crop[metric].mean(),fmt)+(' dB' if metric=='PSNR' else ''),fontsize=12,pad=12)
    colorbar = fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
    colorbar.set_label(label)
    return grid


for metric in metrics:
    fig,ax=plt.subplots(figsize=(6.7,6.0),layout='constrained')
    panel(fig,ax,metric)
    fig.suptitle('Selected M2 checkpoint (epoch 263)',fontsize=14)
    fig.supxlabel('Validation: depth 0 um | 243 images per position | border 0 px',fontsize=10)
    name='M2_absolute_'+metric.replace('MS_SSIM','MS_SSIM')
    for ext in ['png','pdf']:
        fig.savefig(OUT/(name+'.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(18.5,5.8),layout='constrained')
for ax,metric in zip(axes,metrics):panel(fig,ax,metric)
fig.suptitle('M2 absolute reconstruction quality across the 5 x 5 field',fontsize=17)
fig.supxlabel('Selected checkpoint: epoch 263 | Depth 0 um | 243 validation images per position | Border 0 px',fontsize=11)
for ext in ['png','pdf']:
    fig.savefig(OUT/('M2_absolute_quality_all_metrics.'+ext),dpi=300,bbox_inches='tight')
plt.close(fig)
print(position.to_string(index=False))
print('Overall:',{m:float(crop[m].mean()) for m in metrics})
print('Saved M2-only absolute heatmaps:',OUT)
