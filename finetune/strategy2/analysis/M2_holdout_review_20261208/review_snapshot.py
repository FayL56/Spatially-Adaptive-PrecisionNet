"""Evaluate a frozen best-so-far holdout checkpoint; never touch active training.

Output is provisional unless training is complete when the snapshot is taken.
Reuses the prepared holdout evaluator/Method 1 metrics and figures read-only.
"""
import os
import sys
import json
import csv
import shutil
import hashlib
import time
import gc
from pathlib import Path

sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent
ROOT=next(p for p in OUT.parents if (p/'ELEC576_project').is_dir())
EXPERIMENT=ROOT/'ELEC576_project/finetune/ELEC576/M2_position_holdout_20train_5test'
sys.path.insert(0,str(EXPERIMENT))
import holdout_common as C
import evaluate_M2_position_holdout as E
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader


def freeze():
    destination=OUT/'snapshot'
    destination.mkdir(exist_ok=False)
    for attempt in range(3):
        meta=json.loads((EXPERIMENT/'checkpoint_metadata.json').read_text())
        src=Path(meta['best_checkpoint'])
        tmp=destination/'weights.tmp'
        shutil.copyfile(src,tmp)
        if C.sha(tmp)==meta['best_sha256']:
            os.replace(tmp,destination/'best_model.pt')
            break
    else:raise RuntimeError('Best checkpoint changed during snapshot; no inference was started')
    C.json_save(destination/'training_metadata.json',meta)
    shutil.copyfile(EXPERIMENT/'training_log.csv',OUT/'training_log.csv')
    shutil.copyfile(EXPERIMENT/'training_config.json',OUT/'training_config.json')
    C.json_save(OUT/'checkpoint_metadata.json',dict(meta,best_checkpoint=str(destination/'best_model.pt')))
    return meta


def main():
    assert not (OUT/'evaluation/per_crop_metrics.csv').exists(), 'Preserve an existing review'
    C.ready('prepare');C.ready('smoke')
    meta=freeze();C.seed();torch.set_num_threads(4)
    for folder in ['evaluation','figures','reports']:(OUT/folder).mkdir(exist_ok=True)
    _,_,validation,cal=C.records()
    device=torch.device('cuda:0')
    E.HERE=OUT  # Change only the imported evaluator's output destination in memory.
    specs={'M2_holdout':{'kind':'adaptive','checkpoint':str(OUT/'snapshot/best_model.pt'),
                        'description':'Frozen best-so-far epoch %d; completed %d/%d; selected only on seen0 loss; provisional=%s'%
                        (meta['best_epoch'],meta['epoch'],C.CFG['epochs'],not meta['complete'])}}
    for label,spec in C.CFG['references'].items():
        if Path(spec['checkpoint']).is_file():specs[label]=spec
    before={label:C.sha(spec['checkpoint']) for label,spec in specs.items()}
    C.json_save(OUT/'evaluation/reference_definitions.json',specs)
    rng=np.random.default_rng(0);ids=np.arange(1,26);permuted=rng.permutation(ids)
    while np.any(ids==permuted):permuted=rng.permutation(ids)
    permutation=dict(zip(ids.tolist(),permuted.tolist()))
    C.json_save(OUT/'evaluation/ablation_mapping.json',{'seed':0,'permutation':permutation,'constant_psf_id':13})
    loader=DataLoader(C.PairDataset(validation),batch_size=8,shuffle=False,num_workers=0)
    all_rows=[];parameter_counts={}
    for label,spec in specs.items():
        model=E.reference_model(label,spec,device)
        parameter_counts[label]=sum(p.numel() for p in model.parameters())
        cases=['correct','shuffled','constant'] if label=='M2_holdout' else ['correct']
        for ablation in cases:
            count=0;result=[];tick=time.time()
            with torch.inference_mode():
                for batch in loader:
                    gt=batch['im_gt'].to(device)
                    raw=E.predict(model,spec,batch,cal,device,ablation,permutation)
                    score=E.quality(raw.clamp(0,1),gt)
                    inp=E.quality(batch['meas'].to(device),gt)
                    losses=((raw-gt).square().mean((1,2,3))+.2*(raw-gt).abs().mean((1,2,3))).cpu().numpy()
                    for j,(s,i,loss) in enumerate(zip(score,inp,losses)):
                        r=validation[count];assert batch['filename'][j]==r['Filename']
                        result.append(dict(Model=label,Ablation=ablation,Filename=r['Filename'],SourceFilename=r['SourceFilename'],
                            PSF_ID=r['PSF_ID'],GridRow=r['GridRow'],GridColumn=r['GridColumn'],Heldout=int(r['Heldout']),
                            PSNR=float(s[0]),MS_SSIM=float(s[1]),SSIM=float(s[2]),InputPSNR=float(i[0]),
                            PSNRGain=float(s[0]-i[0]),Failure=int(s[1]<.8),RawLoss=float(loss)))
                        count+=1
                    if count%1000==0:print(label,ablation,count,'/6075','%.0fs'%(time.time()-tick),flush=True)
            assert count==6075
            C.write_csv(OUT/'evaluation'/('per_crop_'+label+'_'+ablation+'.csv'),result)
            if ablation=='correct':
                C.write_csv(OUT/'evaluation'/('shared_scores_'+label+'.csv'),[
                    {'Filename':r['Filename'],'psnr_'+label:r['PSNR'],'msssim_'+label:r['MS_SSIM'],'ssim_'+label:r['SSIM']} for r in result])
            all_rows+=result
            print('COMPLETE',label,ablation,'%.1fs'%(time.time()-tick),flush=True)
        if label=='M2_holdout':E.save_coefficient_maps(model,cal,device)
        del model;gc.collect();torch.cuda.empty_cache()
    frame=pd.DataFrame(all_rows)
    selected=frame[(frame.Model=='M2_holdout')&(frame.Ablation=='correct')&(frame.Heldout==0)]
    assert abs(selected.RawLoss.mean()-meta['best_seen_val_loss'])<2e-6, 'Selection loss not reproduced'
    C.write_csv(OUT/'evaluation/per_crop_metrics.csv',all_rows)
    E.summarize(frame);E.galleries(frame,validation,cal,specs,device)
    pd.DataFrame([dict(Model=k,Parameters=v,Status='Not benchmarked: live training on GPU0; avoid confounded timing')
                  for k,v in parameter_counts.items()]).to_csv(OUT/'evaluation/runtime_comparison.csv',index=False)
    assert all(C.sha(spec['checkpoint'])==before[k] for k,spec in specs.items())
    C.verify_protected()
    C.json_save(OUT/'evaluation/evaluation_status.json',{'complete':True,'fingerprint':C.fingerprint(),
        'training_complete_at_snapshot':meta['complete'],'training_completed_epochs':meta['epoch'],
        'selected_epoch':meta['best_epoch'],'validation_samples':6075,'recomputed_seen_val_loss':selected.RawLoss.mean(),
        'snapshot_sha256':before['M2_holdout'],'reference_hashes':before,'training_not_modified':True})
    import plot_M2_position_holdout as P
    P.HERE=OUT;P.main()
    report=OUT/'reports/position_holdout_summary.md'
    original=report.read_text(encoding='utf-8')
    prefix=('# PROVISIONAL REVIEW — training was still running\n\n'
            'Frozen checkpoint from selected epoch **%d**, after **%d/%d** completed epochs. '
            'This is not the final 300-epoch result. Checkpoint selection used only seen-position validation loss. '
            'No weights, training configuration or active training code were modified. '
            'Runtime was not benchmarked while the GPU was shared with training.\n\n'%
            (meta['best_epoch'],meta['epoch'],C.CFG['epochs'])) if not meta['complete'] else ''
    report.write_text(prefix+original,encoding='utf-8')
    print(frame[(frame.Ablation=='correct')&(frame.GridRow==1)&(frame.GridColumn==1)].groupby('Model')[['PSNR','MS_SSIM','SSIM','Failure']].mean().to_string(),flush=True)
    print('REVIEW FINISHED',OUT,flush=True)


if __name__=='__main__':main()
