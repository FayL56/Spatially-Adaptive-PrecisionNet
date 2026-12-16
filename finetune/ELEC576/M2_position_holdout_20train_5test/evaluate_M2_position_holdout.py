"""Explicit post-training evaluation. Never trains, selects or edits checkpoints."""
import argparse
import gc
import time
from holdout_common import *
import pandas as pd
from torch.utils.data import DataLoader
from pytorch_msssim import ms_ssim, ssim


def quality(pred,gt):
    mse=(pred-gt).square().mean((1,2,3)).clamp_min(1e-12)
    return torch.stack([10*torch.log10(1/mse),ms_ssim(pred,gt,data_range=1.,size_average=False),
                        ssim(pred,gt,data_range=1.,size_average=False)],1).cpu().numpy()


def bootstrap(values):
    rng=np.random.default_rng(CFG['bootstrap_seed']);values=np.asarray(values)
    samples=values[rng.integers(0,len(values),size=(CFG['bootstrap_resamples'],len(values)))].mean(1)
    return np.percentile(samples,[2.5,97.5])


def regions(frame):
    r,c=frame.GridRow.to_numpy(),frame.GridColumn.to_numpy()
    held=np.array([(int(a),int(b)) in HOLDOUT for a,b in zip(r,c)])
    masks={'corner_1_1':(r==1)&(c==1),'corner_1_5':(r==1)&(c==5),
           'corner_5_1':(r==5)&(c==1),'corner_5_5':(r==5)&(c==5),
           'corners4':np.isin(r,[1,5])&np.isin(c,[1,5]),'center':(r==3)&(c==3),
           'seen20':~held,'heldout5':held,'all25':np.ones(len(frame),dtype=bool)}
    return masks


def reference_model(label,spec,device):
    if spec['kind']=='m1':
        sys.path.insert(0,str(SHARED))
        from models_m1 import PositionConditionedNet, build_backbone
        model=PositionConditionedNet(build_backbone())
    else:
        mode='adaptive' if spec['kind']=='adaptive' else 'baseline'
        config=dict(CFG['architecture'],mode=mode)
        model=build_model(config)
    model.load_state_dict(torch.load(spec['checkpoint'],map_location='cpu',weights_only=True),strict=True)
    return model.to(device).eval()


def predict(model,spec,batch,cal,device,ablation='correct',permutation=None):
    meas=batch['meas'].to(device)
    if spec['kind']=='adaptive':
        ids=list(map(int,batch['psf_id']))
        if ablation=='shuffled':ids=[permutation[i] for i in ids]
        if ablation=='constant':ids=[13]*len(ids)
        return model(meas,cal.local_context(ids,device,interpolate_missing=False))
    if spec['kind']=='m1':
        xy=batch['sensor_xy'].to(device)
        coords=torch.stack([2*(xy[:,0]-1199)/(3992-1199)-1,2*(xy[:,1]-493)/(3280-493)-1],1)
        return model(meas,coords)
    return model(meas)


def evaluate():
    ready('prepare');ready('smoke');verify_protected()
    meta=json.loads((HERE/'checkpoint_metadata.json').read_text())
    assert meta['complete'], 'Wait for this isolated run to finish before final evaluation'
    assert meta['fingerprint']==fingerprint()
    assert sha(meta['best_checkpoint'])==meta['best_sha256']
    assert sha(meta['final_checkpoint'])==meta['final_sha256']
    _,_,val,cal=records();device=torch.device(CFG['device'])
    specs={'M2_holdout':{'kind':'adaptive','checkpoint':meta['best_checkpoint'],
                       'description':'0um only; random initialization; 300 epochs; 20 train positions; best seen0 loss'},
           'M2_holdout_final':{'kind':'adaptive','checkpoint':meta['final_checkpoint'],
                             'description':'Final epoch; not selected using reporting metrics'}}
    for label,spec in CFG['references'].items():
        if Path(spec['checkpoint']).is_file():specs[label]=spec
    output=HERE/'evaluation'
    assert not (output/'per_crop_metrics.csv').exists(), 'Existing evaluation: preserve it; do not overwrite'
    assert not list(output.glob('per_crop_*.csv')), 'Partial previous evaluation exists; inspect before replacing outputs'
    hashes={k:sha(v['checkpoint']) for k,v in specs.items()}
    rng=np.random.default_rng(0);ids=np.arange(1,26);permuted=rng.permutation(ids)
    while np.any(ids==permuted):permuted=rng.permutation(ids)
    permutation=dict(zip(ids.tolist(),permuted.tolist()))
    json_save(output/'ablation_mapping.json',{'seed':0,'shuffled_position_permutation':permutation,'constant_psf_id':13})
    json_save(output/'reference_definitions.json',specs)
    loader=DataLoader(PairDataset(val),batch_size=20,shuffle=False,num_workers=CFG['workers'])
    rows=[]
    for label,spec in specs.items():
        model=reference_model(label,spec,device)
        cases=['correct','shuffled','constant'] if label=='M2_holdout' else ['correct']
        for ablation in cases:
            count=0;local=[]
            with torch.inference_mode():
                for batch in loader:
                    gt=batch['im_gt'].to(device)
                    pred=predict(model,spec,batch,cal,device,ablation,permutation).clamp(0,1)
                    scores=quality(pred,gt);inputs=quality(batch['meas'].to(device),gt)
                    for j,(score,inp) in enumerate(zip(scores,inputs)):
                        r=val[count];assert r['Filename']==batch['filename'][j]
                        local.append(dict(Model=label,Ablation=ablation,Filename=r['Filename'],
                            SourceFilename=r['SourceFilename'],PSF_ID=r['PSF_ID'],GridRow=r['GridRow'],GridColumn=r['GridColumn'],
                            Heldout=int(r['Heldout']),PSNR=float(score[0]),MS_SSIM=float(score[1]),SSIM=float(score[2]),
                            InputPSNR=float(inp[0]),PSNRGain=float(score[0]-inp[0]),Failure=int(score[1]<.8)))
                        count+=1
                    if count%1000==0:print(label,ablation,count,'/6075',flush=True)
            assert count==6075;rows+=local
            write_csv(output/('per_crop_'+label+'_'+ablation+'.csv'),local)
            # Interoperable shared-protocol columns, joined by Filename.
            if ablation=='correct':
                write_csv(output/('shared_scores_'+label+'.csv'),[
                    {'Filename':r['Filename'],'psnr_'+label:r['PSNR'],'msssim_'+label:r['MS_SSIM'],'ssim_'+label:r['SSIM']} for r in local])
        if label=='M2_holdout':save_coefficient_maps(model,cal,device)
        del model;gc.collect();torch.cuda.empty_cache()
    write_csv(output/'per_crop_metrics.csv',rows)
    summarize(pd.DataFrame(rows))
    galleries(pd.DataFrame(rows),val,cal,specs,device)
    timing(specs,cal,device)
    assert all(sha(v['checkpoint'])==hashes[k] for k,v in specs.items())
    verify_protected()
    json_save(output/'evaluation_status.json',{'complete':True,'fingerprint':fingerprint(),
              'checkpoint_hashes':hashes,'val_rows':6075,'selection':'best seen0 val loss; never heldout/corner',
              'references_missing':[k for k in CFG['references'] if k not in specs]})
    # Report/figures are a separate explicit phase; no hidden launch.
    print('EVALUATION COMPLETE. Run plot_M2_position_holdout.py explicitly to build figures/report.')


def summarize(data):
    out=HERE/'evaluation';correct=data[data.Ablation=='correct'];position=[];regional=[]
    for label,frame in correct.groupby('Model',sort=False):
        for (r,c),f in frame.groupby(['GridRow','GridColumn']):
            position.append(dict(Model=label,GridRow=r,GridColumn=c,Heldout=int((r,c) in HOLDOUT),N=len(f),
                PSNR=f.PSNR.mean(),MS_SSIM=f.MS_SSIM.mean(),SSIM=f.SSIM.mean(),PSNRGain=f.PSNRGain.mean(),FailureRate=f.Failure.mean()))
        for region,mask in regions(frame).items():
            f=frame[mask];regional.append(dict(Model=label,Region=region,N=len(f),PSNR=f.PSNR.mean(),
                MS_SSIM=f.MS_SSIM.mean(),SSIM=f.SSIM.mean(),PSNRGain=f.PSNRGain.mean(),FailureRate=f.Failure.mean()))
    pd.DataFrame(position).to_csv(out/'per_position_metrics.csv',index=False)
    region_df=pd.DataFrame(regional);region_df.to_csv(out/'regional_metrics.csv',index=False)
    region_df[region_df.Region.isin(['seen20','heldout5'])].to_csv(out/'seen_heldout_comparison.csv',index=False)
    worst=pd.DataFrame(position).sort_values('PSNR').groupby('Model',sort=False).head(1)
    worst.to_csv(out/'worst_position_metrics.csv',index=False)
    reference=correct[correct.Model=='M2_holdout'];pairs=[]
    for label in [k for k in correct.Model.unique() if k!='M2_holdout']:
        p=reference.merge(correct[correct.Model==label],on=['Filename','SourceFilename','GridRow','GridColumn'],
                          suffixes=('_new','_ref'),validate='one_to_one')
        assert len(p)==6075
        for metric in ['PSNR','MS_SSIM','SSIM']:
            p['delta']=p[metric+'_new']-p[metric+'_ref']
            for region,mask in regions(p).items():
                values=p[mask].groupby('SourceFilename').delta.mean().to_numpy();ci=bootstrap(values)
                pairs.append(dict(Comparison='M2_holdout - '+label,Metric=metric,Region=region,SourceN=len(values),
                    Mean=values.mean(),Median=np.median(values),SD=values.std(ddof=1),CI95_low=ci[0],CI95_high=ci[1],
                    ShareSourcesImproved=(values>0).mean(),ComparisonType='descriptive; inspect depth/budget/jitter/initialization differences'))
    pd.DataFrame(pairs).to_csv(out/'paired_model_comparisons.csv',index=False)
    ablation=[];abpaired=[]
    for label,frame in data[data.Model=='M2_holdout'].groupby('Ablation'):
        for region,mask in regions(frame).items():
            f=frame[mask];ablation.append(dict(Ablation=label,Region=region,N=len(f),PSNR=f.PSNR.mean(),MS_SSIM=f.MS_SSIM.mean()))
        if label!='correct':
            p=reference.merge(frame,on=['Filename','SourceFilename','GridRow','GridColumn'],suffixes=('_correct','_wrong'),validate='one_to_one')
            p['delta']=p.PSNR_correct-p.PSNR_wrong
            for region,mask in regions(p).items():
                values=p[mask].groupby('SourceFilename').delta.mean().to_numpy();ci=bootstrap(values)
                abpaired.append(dict(Comparison='correct - '+label,Region=region,Mean=values.mean(),Median=np.median(values),
                                     CI95_low=ci[0],CI95_high=ci[1],ShareSourcesImproved=(values>0).mean()))
    pd.DataFrame(ablation).to_csv(out/'psf_ablation.csv',index=False)
    pd.DataFrame(abpaired).to_csv(out/'paired_psf_ablation.csv',index=False)


def save_coefficient_maps(model,cal,device):
    with torch.inference_mode():
        maps=model.unet_model.psf_adapter.mixing_maps(cal.local_context(cal.ids.tolist(),device),(1,1))[:,:,0,0].cpu().numpy()
    f=pd.DataFrame(maps,columns=['Basis%d'%(i+1) for i in range(maps.shape[1])])
    f.insert(0,'PSF_ID',cal.ids);f.to_csv(HERE/'evaluation/coefficient_maps.csv',index=False)


def galleries(data,val,cal,specs,device):
    # Fixed source quantiles, including unfavorable cases; never pick by appearance.
    new=data[(data.Model=='M2_holdout')&(data.Ablation=='correct')]
    baseline=data[(data.Model=='B0')&(data.Ablation=='correct')]
    pair=new.merge(baseline,on=['Filename','SourceFilename','GridRow','GridColumn'],suffixes=('_new','_b0'))
    pair['delta']=pair.PSNR_new-pair.PSNR_b0
    picks=[]
    for position_target,quantiles in [((1,1),[.1,.5,.9]),((3,3),[.5]),((1,3),[.5]),((4,4),[.5])]:
        g=pair[(pair.GridRow==position_target[0])&(pair.GridColumn==position_target[1])]
        for q in quantiles:picks.append(g.iloc[np.argmin(abs(g.delta-g.delta.quantile(q)))].Filename)
    rows=[next(r for r in val if r['Filename']==name) for name in picks]
    batch=next(iter(DataLoader(PairDataset(rows),batch_size=len(rows),num_workers=0)))
    arrays={'ground_truth':batch['im_gt'].numpy()[:,0],'input':batch['meas'].numpy()[:,0]}
    for label,spec in specs.items():
        if label=='M2_holdout_final':continue
        model=reference_model(label,spec,device)
        with torch.inference_mode():arrays[label]=predict(model,spec,batch,cal,device).clamp(0,1).cpu().numpy()[:,0]
        del model;gc.collect();torch.cuda.empty_cache()
    np.savez_compressed(HERE/'evaluation/gallery_arrays.npz',filenames=np.asarray(picks),**arrays)
    json_save(HERE/'evaluation/gallery_selection.json',{'reference':'B0','corner_quantiles':[.1,.5,.9],
                'other_positions_median':[[3,3],[1,3],[4,4]],'filenames':picks})


def timing(specs,cal,device):
    runtime=[]
    assert CFG['runtime']['cudnn_benchmark'] is False
    torch.backends.cudnn.benchmark=False
    for label,spec in specs.items():
        if label=='M2_holdout_final':continue
        model=reference_model(label,spec,device)
        r={'Model':label,'Parameters':sum(p.numel() for p in model.parameters()),'Size':3072,
           'GPU':torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
           'Warmup':3,'Repeats':20,'Precision':'float32','cuDNNBenchmark':False,
           'matmul_TF32':torch.backends.cuda.matmul.allow_tf32,'cuDNN_TF32':torch.backends.cudnn.allow_tf32,
           'Scope':'network+condition encoder; excludes I/O/context creation',
           'Condition':'constant center PSF/coordinate execution benchmark; full-field affine not supplied','Status':'ok'}
        image=None;ctx=None;coords=None
        try:
            image=torch.zeros(1,1,3072,3072,device=device)
            ctx=cal.local_context([13],device) if spec['kind']=='adaptive' else None
            coords=torch.zeros(1,2,device=device) if spec['kind']=='m1' else None
            def call():
                return model(image,ctx) if spec['kind']=='adaptive' else model(image,coords) if spec['kind']=='m1' else model(image)
            with torch.inference_mode():
                for _ in range(3):call()
                if device.type=='cuda':torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
                durations=[]
                for _ in range(20):
                    tick=time.perf_counter();call()
                    if device.type=='cuda':torch.cuda.synchronize(device)
                    durations.append((time.perf_counter()-tick)*1000)
            r.update(Median_ms=float(np.median(durations)),FPS=1000/np.median(durations),
                     Peak_GiB=torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else None)
        except torch.cuda.OutOfMemoryError:r['Status']='OOM; no estimate'
        finally:
            image=None;ctx=None;coords=None;del model;gc.collect();torch.cuda.empty_cache()
        runtime.append(r)
    pd.DataFrame(runtime).to_csv(HERE/'evaluation/runtime_comparison.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluate',action='store_true',required=True,help='Explicitly execute inference after completed training')
    p.parse_args();evaluate()
