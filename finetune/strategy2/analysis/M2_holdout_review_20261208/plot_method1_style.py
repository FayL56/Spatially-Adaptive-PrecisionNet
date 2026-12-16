"""Method-1-style absolute heatmaps and interoperable score table; saved scores only."""
import os
import sys
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
dll=Path(sys.executable).parent/'Library/bin'
dll_handle=os.add_dll_directory(str(dll)) if dll.is_dir() else None
import numpy as np
import pandas as pd
import torch
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'figures/.mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def main():
    meta=json.loads((HERE/'snapshot/training_metadata.json').read_text())
    status=json.loads((HERE/'evaluation/evaluation_status.json').read_text())
    assert status['complete'] and status['snapshot_sha256']==meta['best_sha256']
    data=pd.read_csv(HERE/'evaluation/per_crop_metrics.csv')
    positions=pd.read_csv(HERE/'evaluation/per_position_metrics.csv')
    regions=pd.read_csv(HERE/'evaluation/regional_metrics.csv')
    paired=pd.read_csv(HERE/'evaluation/paired_model_comparisons.csv')
    configs=json.loads((HERE/'training_config.json').read_text())
    models=['B0','B1','M1','M2_original','M2_holdout']
    models=[m for m in models if m in positions.Model.unique()]
    labels={'B0':'B0 reference','B1':'B1 (mix50, best loss)',
            'M1':'M1 (mix50+jitter, best loss)', 'M2_original':'Original M2 (trained all25)',
            'M2_holdout':'New M2 (20 train / 5 held out)'}
    holdout={(1,3),(2,5),(3,1),(4,4),(5,2)}
    prefix='PROVISIONAL | ' if not meta['complete'] else ''
    note=prefix+'selected epoch %d | %d/%d epochs complete at snapshot | 0 um | 243 validation images per position'%(meta['best_epoch'],meta['epoch'],configs['epochs'])
    def save(fig,name):
        for ext in ['png','pdf']:fig.savefig(HERE/'figures'/(name+'.'+ext),dpi=250,bbox_inches='tight')
        plt.close(fig)
    def draw(ax,f,metric,low,high,title):
        a=f.pivot(index='GridRow',columns='GridColumn',values=metric).sort_index().to_numpy()
        im=ax.imshow(a,cmap='viridis',vmin=low,vmax=high,origin='upper')
        fmt='.2f' if metric=='PSNR' else '.3f'
        for (r,c),v in np.ndenumerate(a):
            ax.text(c,r,format(v,fmt),ha='center',va='center',fontsize=9,
                    color='black' if (v-low)/(high-low)>.65 else 'white')
        ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(5),range(1,6))
        ax.set_xlabel('Grid column');ax.set_ylabel('Grid row');ax.set_title(title,fontsize=11)
        for r,c in holdout:ax.add_patch(Rectangle((c-1.5,r-1.5),1,1,fill=False,edgecolor='red',linestyle='--',linewidth=1.8))
        return im
    new=positions[positions.Model=='M2_holdout']
    fig,axes=plt.subplots(1,3,figsize=(18,5.5),layout='constrained')
    for ax,metric in zip(axes,['PSNR','SSIM','MS_SSIM']):
        im=draw(ax,new,metric,new[metric].min()-.001,new[metric].max()+.001,
                'M2 '+metric.replace('_','-')+' | mean %.3f'%new[metric].mean())
        fig.colorbar(im,ax=ax,label='dB' if metric=='PSNR' else metric.replace('_','-'),shrink=.8)
    fig.suptitle('New M2 absolute reconstruction quality',fontsize=16)
    fig.supxlabel(note+'\nRed dashed boxes: five positions excluded from training and checkpoint selection',fontsize=10)
    save(fig,'M2_absolute_quality')
    for metric in ['PSNR','SSIM','MS_SSIM']:
        # Shared color scale within the same metric, matching Method 1 plots.
        low,high=positions[metric].min(),positions[metric].max()
        fig,axes=plt.subplots(2,3,figsize=(16,10),layout='constrained')
        for ax,label in zip(axes.flat,models):
            f=positions[positions.Model==label]
            im=draw(ax,f,metric,low,high,labels[label])
        for ax in list(axes.flat)[len(models):]:ax.axis('off')
        fig.colorbar(im,ax=list(axes.flat),label='PSNR (dB)' if metric=='PSNR' else metric.replace('_','-'),shrink=.65)
        fig.suptitle(metric.replace('_','-')+' | identical in-focus validation pairs',fontsize=16)
        fig.supxlabel(note+'\nTraining settings differ; original M2 trained on all25. Reference M1 is best seen-loss, not frontier epoch44.',fontsize=10)
        save(fig,'Method1_style_absolute_'+metric)
    base=pd.read_csv(configs['val_manifest'])
    for label in models:
        f=data[(data.Model==label)&(data.Ablation=='correct')]
        s=f[['Filename','PSNR','MS_SSIM','SSIM']].rename(columns={
            'PSNR':'psnr_'+label,'MS_SSIM':'msssim_'+label,'SSIM':'ssim_'+label})
        base=base.merge(s,on='Filename',validate='one_to_one')
    assert len(base)==6075
    base.to_csv(HERE/'evaluation/per_crop_wide.csv',index=False)
    selection=regions[regions.Region.isin(['corner_1_1','corners4','center','seen20','heldout5','all25'])]
    selection.to_csv(HERE/'evaluation/Method1_style_headline_metrics.csv',index=False)
    print('HEADLINE\n',selection.to_string(index=False))
    print('PAIRED NEW M2\n',paired[(paired.Metric=='PSNR')&paired.Region.isin(['corner_1_1','seen20','heldout5','all25'])].to_string(index=False))
    print('Method 1 style plots and per_crop_wide.csv saved.')


if __name__=='__main__':main()
