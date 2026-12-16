"""Read-only checkpoint evaluation on the shared in-focus validation split.

Writes only into this new analysis directory. Never trains or edits source data.
Metric formulas, clipping and regions follow ELEC576/eval_baseline2.py.
"""
import os
import sys
import gc
import csv
import json
import time
import hashlib
from pathlib import Path

DLL = Path(sys.executable).parent / 'Library/bin'
DLL_HANDLE = os.add_dll_directory(str(DLL)) if DLL.is_dir() else None
import numpy as np
# Older NumPy runtime reading NumPy-2 RNG objects in our trusted checkpoints.
import numpy.core.multiarray
import numpy.core.numeric
sys.modules.setdefault('numpy._core', np.core)
sys.modules.setdefault('numpy._core.multiarray', np.core.multiarray)
sys.modules.setdefault('numpy._core.numeric', np.core.numeric)
import pandas as pd
import torch
from PIL import Image
from pytorch_msssim import ms_ssim, ssim

OUT = Path(__file__).resolve().parent
ROOT = next(p for p in OUT.parents if (p/'ELEC576_project/finetune/strategy2').is_dir())
PROJECT = ROOT/'ELEC576_project'
S1 = PROJECT/'finetune/ELEC576'
S2 = PROJECT/'finetune/strategy2'
DATA = PROJECT/'forwardModel/Training_Data/ELEC576_realPSF_center_infocus_coordinate'
RUN = S2/'saved_data/method2_adaptive_new'
sys.path.insert(0, str(S2))
from method2_model import build_model
from psf_calibration import PSFCalibration
# Load the default-backbone implementation before the M1 path resolver runs.
# Strict state loading checks the original unchanged backbone tensor keys.
sys.path.insert(0, str(S1))
from models_m1 import PositionConditionedNet, build_backbone
from manifest_dataset import normalize_coords
import eval_baseline2 as shared

os.environ.setdefault('MPLCONFIGDIR', str(OUT/'.mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

torch.set_num_threads(4)
torch.manual_seed(0)
torch.backends.cudnn.benchmark = True
DEVICE = torch.device('cuda:0')
HOLDOUT = {(1,3),(3,1),(2,5),(5,2),(4,4)}
CONFIG = json.loads((RUN/'args.json').read_text())
SPECS = {
    'B0': ROOT/'finetune/saved_data/finetuned_20261030_probe3/model.pt',
    'B1': S1/'runs/b1/best_model.pt',
    'M1': S1/'runs/m1/best_model.pt',
    'M2': RUN/'model.pt',
    'M2_last': RUN/'model_epoch_300.pt',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def savefig(fig, name):
    fig.savefig(OUT/(name+'.png'), dpi=220, bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'), bbox_inches='tight')
    plt.close(fig)


def model_for(label):
    if label.startswith('M2'):
        model = build_model(CONFIG)
    elif label == 'M1':
        model = PositionConditionedNet(build_backbone())
    else:
        model = build_backbone()
    model.load_state_dict(load(SPECS[label]), strict=True)
    return model.to(DEVICE).eval()


def forward(model, label, image, rows, calibration, ablation='correct'):
    if label.startswith('M2'):
        ids = [int(r['PSF_ID']) for r in rows]
        if ablation == 'shuffled':
            ids = [PERMUTATION[i] for i in ids]
        elif ablation == 'constant':
            ids = [13]*len(ids)  # fixed measured center PSF, not averaged optics
        context = calibration.local_context(ids, DEVICE)
        return model(image, context)
    if label == 'M1':
        x,y = normalize_coords([float(r['SensorX_px']) for r in rows],
                               [float(r['SensorY_px']) for r in rows])
        coords = torch.from_numpy(np.stack([x,y],1)).to(DEVICE)
        return model(image, coords)
    return model(image)


def image_tensor(rows, key):
    arrays = []
    for r in rows:
        path = DATA/Path(r[key].replace('\\','/'))
        with Image.open(path) as im:
            a = np.array(im)
        assert a.dtype == np.uint8 and a.shape == (320,320), path
        arrays.append(a.astype(np.float32)/255)
    return torch.from_numpy(np.stack(arrays)[:,None]).to(DEVICE)


def metrics(pred, target):
    mse = (pred-target).square().mean((1,2,3)).clamp_min(1e-12)
    return torch.stack([10*torch.log10(1/mse),
                        ms_ssim(pred,target,data_range=1,size_average=False),
                        ssim(pred,target,data_range=1,size_average=False)],1).cpu().numpy()


def masks(frame):
    ring = np.maximum(abs(frame.GridRow.to_numpy()-3),abs(frame.GridColumn.to_numpy()-3))
    corner = (abs(frame.GridRow.to_numpy()-3)==2)&(abs(frame.GridColumn.to_numpy()-3)==2)
    result = shared.region_masks(ring, corner)
    result['corner_1_1'] = (frame.GridRow.to_numpy()==1)&(frame.GridColumn.to_numpy()==1)
    h = np.array([(int(r),int(c)) in HOLDOUT for r,c in zip(frame.GridRow,frame.GridColumn)])
    result['protocol_seen20'] = ~h
    result['protocol_holdout5'] = h
    return result


def bootstrap(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(0)
    means = values[rng.integers(0,len(values),size=(2000,len(values)))].mean(1)
    return np.percentile(means,[2.5,97.5])


def audit():
    records=[]
    for label,path in SPECS.items():
        if label == 'M2_last': continue
        if label == 'B0':
            args=json.loads((path.parent/'args.json').read_text())
            records.append(dict(Model=label,Checkpoint=str(path),SHA256=sha(path),
                Initialization='random (original pretrained reference)',CompletedEpochs='not verifiable from available history',
                RequestedEpochs=args['epochs'],OptimizerSteps='not available',TrainPositions=25,
                DepthMixture='original selected PSFs; exact historical list unverified',LR=args['lr'],
                BatchSize=args['batch_size'],Loss='MSE + 0.2 L1',Seed='not recorded',
                Selection='original validation loss; epoch/log not available',BestEpoch='not available'))
            continue
        folder=path.parent
        args=json.loads((folder/'args.json').read_text())
        ck=load(folder/'last.pt')
        hist=pd.read_csv(folder/'history.csv')
        h=hist[hist.epoch>=0].copy()
        best=h.loc[h.val_loss.idxmin()]
        steps=sorted({int(v['step']) for v in ck['optimizer']['state'].values() if 'step' in v})
        if label=='M2':
            completed=int(ck['epoch'])
            assert completed == 300 == int(hist.epoch.max())
            assert steps==[822600]
            assert abs(float(h.val_loss.min())-float(ck['best_val_loss']))<1e-10
            assert all(torch.equal(v,load(SPECS['M2_last'])[k]) for k,v in ck['model'].items())
            depths='0 um only'; positions=25; initial='RANDOM (load_path=null)'
            selection='all 25 positions, including protocol held-out5'
            lr=args['lr']; bestepoch=int(best.epoch)
        else:
            completed=int(ck['epoch'])+1
            assert int(h.epoch.max())==int(ck['epoch'])
            assert int(ck['best_epoch'])==int(best.epoch)
            manifest=Path(args['train_manifest'])
            if not manifest.is_absolute(): manifest=PROJECT/'finetune'/manifest
            mf=pd.read_csv(manifest)
            assert not mf.Heldout.any()
            positions=mf.PSF_ID.nunique(); depths=json.dumps(mf.Depth_um.value_counts().sort_index().to_dict())
            initial='B0';selection='seen20 validation only';lr=args['lr_backbone'];bestepoch=int(best.epoch)+1
        records.append(dict(Model=label,Checkpoint=str(path),SHA256=sha(path),Initialization=initial,
            CompletedEpochs=completed,RequestedEpochs=args['epochs'],OptimizerSteps=str(steps),
            TrainPositions=positions,DepthMixture=depths,LR=lr,BatchSize=args['batch_size'],
            Loss='MSE + 0.2 L1',Seed=args['seed'],Selection=selection,BestEpoch=bestepoch))
        print('AUDIT',records[-1],flush=True)
    pd.DataFrame(records).to_csv(OUT/'model_training_comparison.csv',index=False)
    return records


def evaluate(rows):
    calibration=PSFCalibration(CONFIG['calibration'])
    for label in SPECS:
        ablations=['correct','shuffled','constant'] if label=='M2' else ['correct']
        model=model_for(label)
        for ablation in ablations:
            dest=OUT/('per_crop_'+label+'_'+ablation+'.csv')
            if dest.exists():
                old=pd.read_csv(dest)
                assert len(old)==len(rows) and old.Filename.tolist()==[r['Filename'] for r in rows]
                print('Reuse complete analysis',dest.name,flush=True);continue
            tick=time.time();records=[]
            with torch.inference_mode():
                for start in range(0,len(rows),16):
                    batch=rows[start:start+16]
                    image,target=image_tensor(batch,'CapturePath'),image_tensor(batch,'GroundTruthPath')
                    raw=forward(model,label,image,batch,calibration,ablation)
                    loss=(raw-target).square().mean((1,2,3))+.2*(raw-target).abs().mean((1,2,3))
                    scores=metrics(raw.clamp(0,1),target); inp=metrics(image,target)
                    for r,s,i,l in zip(batch,scores,inp,loss.cpu().numpy()):
                        records.append(dict(Model=label,Ablation=ablation,Filename=r['Filename'],
                            SourceFilename=r['SourceFilename'],PSF_ID=int(r['PSF_ID']),
                            GridRow=int(r['GridRow']),GridColumn=int(r['GridColumn']),
                            PSNR=float(s[0]),MS_SSIM=float(s[1]),SSIM=float(s[2]),
                            InputPSNR=float(i[0]),PSNRGain=float(s[0]-i[0]),RawLoss=float(l)))
                    if start%512==0:
                        print(label,ablation,len(records),'/',len(rows),'%.1fs'%(time.time()-tick),flush=True)
            pd.DataFrame(records).to_csv(dest,index=False)
            print('COMPLETE',label,ablation,'%.1fs'%(time.time()-tick),flush=True)
        del model;gc.collect();torch.cuda.empty_cache()


def summarize():
    frames=[pd.read_csv(p) for p in sorted(OUT.glob('per_crop_*.csv'))]
    data=pd.concat(frames,ignore_index=True)
    absolute=data[data.Ablation=='correct']
    regional=[];position=[]
    for label,f in absolute.groupby('Model',sort=False):
        for region,mask in masks(f).items():
            g=f[mask]
            regional.append(dict(Model=label,Region=region,N=len(g),PSNR=g.PSNR.mean(),
                MS_SSIM=g.MS_SSIM.mean(),SSIM=g.SSIM.mean(),PSNRGain=g.PSNRGain.mean(),
                FailureRate_MS_SSIM_lt_08=(g.MS_SSIM<.8).mean()))
        for (r,c),g in f.groupby(['GridRow','GridColumn']):
            position.append(dict(Model=label,GridRow=r,GridColumn=c,N=len(g),PSNR=g.PSNR.mean(),
                MS_SSIM=g.MS_SSIM.mean(),SSIM=g.SSIM.mean(),PSNRGain=g.PSNRGain.mean()))
    reg=pd.DataFrame(regional);pos=pd.DataFrame(position)
    reg.to_csv(OUT/'regional_metrics.csv',index=False)
    reg[reg.Region=='corner_1_1'].to_csv(OUT/'corner_1_1_statistics.csv',index=False)
    reg[reg.Region.str.startswith('protocol_')].to_csv(OUT/'seen_unseen_statistics.csv',index=False)
    base=absolute[absolute.Model=='M2']
    comparisons=[]
    for comparator in ['B0','B1','M1','M2_last']:
        other=absolute[absolute.Model==comparator]
        pair=base.merge(other,on=['Filename','SourceFilename','GridRow','GridColumn'],suffixes=('_M2','_ref'),validate='one_to_one')
        assert len(pair)==6075
        for metric in ['PSNR','MS_SSIM']:
            pair['delta']=pair[metric+'_M2']-pair[metric+'_ref']
            for region,mask in masks(pair).items():
                sub=pair[mask]; grouped=sub.groupby('SourceFilename').delta.mean().to_numpy()
                ci=bootstrap(grouped)
                comparisons.append(dict(Comparison='M2 - '+comparator,Metric=metric,Region=region,
                    N_crops=len(sub),N_sources=len(grouped),Mean=sub.delta.mean(),Median=sub.delta.median(),
                    SD=sub.delta.std(),ImprovedCropProportion=(sub.delta>0).mean(),
                    ImprovedSourceProportion=(grouped>0).mean(),CI95_low=ci[0],CI95_high=ci[1],
                    Interpretation='descriptive/confounded; protocol holdouts were seen by M2'))
            if metric=='PSNR':
                for (r,c),sub in pair.groupby(['GridRow','GridColumn']):
                    pos.loc[(pos.Model=='M2')&(pos.GridRow==r)&(pos.GridColumn==c), 'DeltaPSNR_vs_'+comparator]=sub.delta.mean()
    pos.to_csv(OUT/'per_position_metrics.csv',index=False)
    comparison=pd.DataFrame(comparisons)
    comparison.to_csv(OUT/'paired_model_comparisons.csv',index=False)
    abl=[]
    for name,f in data[data.Model=='M2'].groupby('Ablation'):
        for region,mask in masks(f).items():
            g=f[mask];abl.append(dict(Ablation=name,Region=region,N=len(g),PSNR=g.PSNR.mean(),MS_SSIM=g.MS_SSIM.mean()))
    pd.DataFrame(abl).to_csv(OUT/'psf_conditioning_ablation.csv',index=False)
    # Paired source-level confidence intervals for useful optical conditioning.
    abpaired=[]
    for wrong in ['shuffled','constant']:
        f=data[(data.Model=='M2')&(data.Ablation==wrong)]
        p=base.merge(f,on=['Filename','SourceFilename','GridRow','GridColumn'],suffixes=('_correct','_wrong'),validate='one_to_one')
        for region,mask in masks(p).items():
            sub=p[mask].copy();sub['delta']=sub.PSNR_correct-sub.PSNR_wrong
            means=sub.groupby('SourceFilename').delta.mean().to_numpy();ci=bootstrap(means)
            abpaired.append(dict(Comparison='correct - '+wrong,Region=region,MeanPSNR=sub.delta.mean(),CI95_low=ci[0],CI95_high=ci[1]))
    pd.DataFrame(abpaired).to_csv(OUT/'paired_psf_ablation.csv',index=False)
    make_figures(data,reg,pos,comparison)
    return data,reg,pos,comparison


def make_figures(data,reg,pos,comparison):
    models=['B0','B1','M1','M2']
    for metric,title in [('PSNR','PSNR (dB)'),('MS_SSIM','MS-SSIM')]:
        v=pos[pos.Model.isin(models)][metric];fig,axes=plt.subplots(1,4,figsize=(16,4),layout='constrained')
        for label,ax in zip(models,axes):
            a=pos[pos.Model==label].pivot(index='GridRow',columns='GridColumn',values=metric).to_numpy()
            im=ax.imshow(a,vmin=v.min(),vmax=v.max(),cmap='viridis')
            for (r,c),z in np.ndenumerate(a): ax.text(c,r,('%.2f' if metric=='PSNR' else '%.3f')%z,ha='center',va='center',fontsize=8,color='white')
            ax.set_title(label);ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(5),range(1,6));ax.set_xlabel('Grid column');ax.set_ylabel('Grid row')
            ax.add_patch(Rectangle((-.5,-.5),1,1,fill=False,edgecolor='red',lw=2))
        fig.colorbar(im,ax=axes,label=title,shrink=.7);fig.suptitle('Shared validation, depth 0, border 0; training protocols differ')
        savefig(fig,'absolute_'+metric)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    grids=[pos[pos.Model=='M2'].pivot(index='GridRow',columns='GridColumn',values='DeltaPSNR_vs_'+b).to_numpy() for b in ['B1','M1']]
    limit=max(abs(np.array(grids)).max(),.01)
    for ax,g,b in zip(axes,grids,['B1','M1']):
        im=ax.imshow(g,cmap='RdBu_r',vmin=-limit,vmax=limit)
        for (r,c),z in np.ndenumerate(g):ax.text(c,r,'%+.2f'%z,ha='center',va='center',fontsize=9)
        ax.set_title('M2 - '+b);ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(5),range(1,6));ax.add_patch(Rectangle((-.5,-.5),1,1,fill=False,edgecolor='black',lw=2))
    fig.colorbar(im,ax=axes,label='Paired PSNR difference (dB)');fig.suptitle('Descriptive differences; initialization/training/holdouts differ')
    savefig(fig,'paired_psnr_heatmaps')
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for ax,region in zip(axes,['corner_1_1','all25','protocol_holdout5']):
        for b in ['B1','M1']:
            m=data[(data.Model=='M2')&(data.Ablation=='correct')];ref=data[(data.Model==b)&(data.Ablation=='correct')]
            p=m.merge(ref,on=['Filename','SourceFilename','GridRow','GridColumn'],suffixes=('_m','_b'))
            sub=p[masks(p)[region]].copy();sub['delta']=sub.PSNR_m-sub.PSNR_b
            values=sub.groupby('SourceFilename').delta.mean()
            stat=comparison[(comparison.Comparison=='M2 - '+b)&(comparison.Metric=='PSNR')&(comparison.Region==region)].iloc[0]
            ax.hist(values,bins=24,alpha=.45,label='%s mean %+.2f CI [%+.2f,%+.2f]'%(b,stat.Mean,stat.CI95_low,stat.CI95_high))
        ax.axvline(0,color='black',lw=1);ax.set_title(region);ax.set_xlabel('Source-mean PSNR delta (dB)');ax.legend(fontsize=7)
    savefig(fig,'paired_improvement_distributions')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    h=pd.read_csv(RUN/'history.csv');best=h.loc[h.val_loss.idxmin()]
    axes[0].plot(h.epoch,h.train_loss,label='M2 training');axes[0].plot(h.epoch,h.val_loss,label='M2 validation')
    axes[0].axvline(best.epoch,color='green',ls='--',label='selected epoch %d'%best.epoch)
    axes[0].axvline(h.epoch.max(),color='gray',ls=':',label='last epoch');axes[0].legend();axes[0].set_ylabel('MSE + 0.2 L1')
    axes[1].plot(h.epoch,h.val_psnr,label='M2 logged validation PSNR');axes[1].legend();axes[1].set_ylabel('PSNR (dB)')
    for ax in axes:ax.set_xlabel('Completed epoch');ax.grid(alpha=.2)
    fig.suptitle('M2 training; B1/M1 curves not overlaid because training/selection differ')
    savefig(fig,'training_validation_curves')


def gallery(data,rows):
    m=data[(data.Model=='M2')&(data.Ablation=='correct')]
    b=data[(data.Model=='B1')&(data.Ablation=='correct')]
    p=m.merge(b,on=['Filename','SourceFilename','GridRow','GridColumn'],suffixes=('_m','_b'))
    corner=p[(p.GridRow==1)&(p.GridColumn==1)].copy();corner['delta']=corner.PSNR_m-corner.PSNR_b
    picks=[]
    for quantile in [.5,.9,.1]:
        target=corner.delta.quantile(quantile)
        picks.append(('corner_delta_quantile_'+str(quantile),corner.iloc[np.argmin(abs(corner.delta-target))].Filename))
    for group,condition in [('center',(p.GridRow==3)&(p.GridColumn==3)),('protocol_holdout_1_3',(p.GridRow==1)&(p.GridColumn==3))]:
        g=p[condition].copy();g['delta']=g.PSNR_m-g.PSNR_b
        picks.append((group,g.iloc[np.argmin(abs(g.delta-g.delta.median()))].Filename))
    (OUT/'gallery_selection.json').write_text(json.dumps(picks,indent=2))
    lookup={r['Filename']:r for r in rows};samples=[lookup[name] for _,name in picks]
    calibration=PSFCalibration(CONFIG['calibration'])
    image,target=image_tensor(samples,'CapturePath'),image_tensor(samples,'GroundTruthPath')
    arrays={'Ground truth':target.cpu().numpy()[:,0],'Input':image.cpu().numpy()[:,0]}
    for label in ['B0','B1','M1','M2']:
        model=model_for(label)
        with torch.inference_mode(): arrays[label]=forward(model,label,image,samples,calibration).clamp(0,1).cpu().numpy()[:,0]
        del model;gc.collect();torch.cuda.empty_cache()
    for i,(description,name) in enumerate(picks):
        fig,axes=plt.subplots(2,6,figsize=(17,6),layout='constrained')
        for j,(label,a) in enumerate(arrays.items()):
            axes[0,j].imshow(a[i],cmap='gray',vmin=0,vmax=1)
            title=label
            if label in ['B0','B1','M1','M2']:
                r=data[(data.Model==label)&(data.Ablation=='correct')&(data.Filename==name)].iloc[0]
                title+='\n%.2f dB / %.3f MS-SSIM'%(r.PSNR,r.MS_SSIM)
            axes[0,j].set_title(title,fontsize=9)
            if label!='Ground truth':axes[1,j].imshow(abs(a[i]-arrays['Ground truth'][i]),cmap='magma',vmin=0,vmax=.3)
            for ax in axes[:,j]:ax.axis('off')
        fig.suptitle(description+' | '+name+' | error scale [0,0.3]')
        savefig(fig,'gallery_'+str(i+1))


def coefficients():
    model=model_for('M2');cal=PSFCalibration(CONFIG['calibration'])
    context=cal.local_context(cal.ids.tolist(),DEVICE)
    with torch.inference_mode(): maps=model.unet_model.psf_adapter.mixing_maps(context,(1,1))[:,:,0,0].cpu().numpy()
    table=pd.DataFrame(maps,columns=['Basis%d'%(i+1) for i in range(maps.shape[1])]);table.insert(0,'PSF_ID',cal.ids)
    table.to_csv(OUT/'adaptive_coefficients.csv',index=False)
    fig,axes=plt.subplots(1,maps.shape[1],figsize=(13,3),layout='constrained')
    for k,ax in enumerate(axes):
        grid=np.full((5,5),np.nan)
        for value,(r,c) in zip(maps[:,k],cal.grid):grid[r-1,c-1]=value
        im=ax.imshow(grid,vmin=0,vmax=1,cmap='viridis');ax.set_title('Basis %d'%(k+1));ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(5),range(1,6))
    fig.colorbar(im,ax=axes,label='Softmax mixing coefficient');fig.suptitle('One constant mixing vector per PSF patch; gate %.3f'%float(model.unet_model.psf_adapter.gate))
    savefig(fig,'psf_mixing_coefficients')
    del model;gc.collect();torch.cuda.empty_cache()


def timing():
    records=[];cal=PSFCalibration(CONFIG['calibration'])
    for label in ['B0','B1','M1','M2']:
        model=model_for(label)
        rec=dict(Model=label,Parameters=sum(p.numel() for p in model.parameters()),Device=str(DEVICE),GPU=torch.cuda.get_device_name(DEVICE),Input='1x1x3072x3072',Precision='float32',Warmup=3,Repeats=10,Scope='network forward incl condition encoder; excludes I/O and condition construction',Conditioning='none' if label in ['B0','B1'] else 'constant center-PSF context: execution benchmark only; full-FOV affine not available',Status='ok')
        try:
            image=torch.zeros(1,1,3072,3072,device=DEVICE)
            context=cal.local_context([13],DEVICE) if label=='M2' else None
            coords=torch.zeros(1,2,device=DEVICE) if label=='M1' else None
            def call():
                return model(image,context) if label=='M2' else model(image,coords) if label=='M1' else model(image)
            with torch.inference_mode():
                for _ in range(3):call()
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();times=[]
                for _ in range(10):
                    tick=time.perf_counter();call();torch.cuda.synchronize();times.append((time.perf_counter()-tick)*1000)
            rec.update(Median_ms=float(np.median(times)),FPS=1000/np.median(times),Peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        except torch.cuda.OutOfMemoryError:
            rec['Status']='OOM at 3072x3072; no latency estimate'
        finally:
            image=None;context=None;coords=None;del model;gc.collect();torch.cuda.empty_cache()
        records.append(rec);print('TIMING',rec,flush=True)
    pd.DataFrame(records).to_csv(OUT/'runtime_comparison.csv',index=False)


if __name__=='__main__':
    assert torch.cuda.is_available()
    assert all(p.is_file() for p in SPECS.values())
    assert sha(DATA/'dataset_metadata.csv')==CONFIG['metadata_sha256']
    assert sha(Path(CONFIG['calibration']))==CONFIG['calibration_cache_sha256']
    protected={str(p):sha(p) for p in set(SPECS.values())|{RUN/'last.pt',DATA/'dataset_metadata.csv',Path(CONFIG['calibration'])}}
    (OUT/'protected_hashes_before.json').write_text(json.dumps(protected,indent=2))
    records=audit()
    metadata=pd.read_csv(DATA/'dataset_metadata.csv');rows=metadata[(metadata.Split=='val')&(metadata.Depth_um==0)].to_dict('records')
    assert len(rows)==6075 and len({r['SourceFilename'] for r in rows})==243
    assert not(set(metadata[metadata.Split=='train'].SourceFilename)&set(metadata[metadata.Split=='val'].SourceFilename))
    assert metadata[(metadata.Split=='train')&(metadata.Depth_um==0)].PSF_ID.nunique()==25
    rng=np.random.default_rng(0);ids=np.arange(1,26)
    # Fixed bijection across calibration positions, reject fixed points.
    permutation=rng.permutation(ids)
    while np.any(permutation==ids):permutation=rng.permutation(ids)
    PERMUTATION=dict(zip(ids.tolist(),permutation.tolist()))
    (OUT/'ablation_permutation.json').write_text(json.dumps(PERMUTATION,indent=2))
    evaluate(rows)
    data,reg,pos,comparison=summarize()
    print('HEADLINE CORNER\n',reg[reg.Region=='corner_1_1'].to_string(index=False),flush=True)
    print('PAIRED CORNER\n',comparison[(comparison.Region=='corner_1_1')&(comparison.Metric=='PSNR')].to_string(index=False),flush=True)
    gallery(data,rows);coefficients();timing()
    assert all(sha(Path(p))==value for p,value in protected.items())
    (OUT/'verification.json').write_text(json.dumps(dict(protected_files_unchanged=True,validation_crops=len(rows),sources=243,positions=25,border=0,depth_um=0,bootstrap_resamples=2000,bootstrap_seed=0,device=str(DEVICE)),indent=2))
    print('EVALUATION FINISHED',OUT,flush=True)
