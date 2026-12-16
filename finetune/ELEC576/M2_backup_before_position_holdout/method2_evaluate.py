"""Paired evaluation and PSF ablation for existing one-PSF-per-patch data."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from method2_data import load_records,PairDataset
from method2_model import build_model,compatible_weights
from method2_metrics import quality
from psf_calibration import PSFCalibration
from training_cuda1 import choose_device,batch_context


def benchmark(model,image,context,device,warmup=5,repeats=20):
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup): model(image,context)
        if device.type=='cuda':
            torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
            before=torch.cuda.memory_allocated(device)
        else: before=0
        tick=time.perf_counter()
        for _ in range(repeats): model(image,context)
        if device.type=='cuda': torch.cuda.synchronize(device)
        ms=(time.perf_counter()-tick)*1000/repeats
    return dict(milliseconds_per_frame=ms,fps=1000/ms,parameters=sum(p.numel() for p in model.parameters()),
                peak_allocated_mb=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
                incremental_peak_mb=(torch.cuda.max_memory_allocated(device)-before)/2**20 if device.type=='cuda' else None,
                scope='network forward, includes PSF encoder; excludes image I/O and map preparation',
                conditioning='calibrated_spatial_field' if context is not None and 'weights' in context else 'one_PSF_per_patch' if context is not None else 'none',
                image_size=list(image.shape[-2:]),device=str(device),
                hardware=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU')


def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def plot_regions(rows,output):
    os.environ.setdefault('MPLCONFIGDIR',str(output/'.mplcache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups=['center','middle','edge','corner']
    labels=sorted({r['label'] for r in rows if r['ablation']=='correct'})
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,metric in zip(axes,['psnr','ssim']):
        for label in labels:
            means=[np.mean([r[metric] for r in rows if r['label']==label and r['ablation']=='correct' and r['region']==g])
                   if any(r['label']==label and r['ablation']=='correct' and r['region']==g for r in rows) else np.nan for g in groups]
            ax.plot(groups,means,marker='o',label=label)
        ax.set_ylabel('PSNR (dB)' if metric=='psnr' else 'SSIM')
        ax.set_xlabel('Calibrated FOV position of the whole patch');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Paired in-focus patch evaluation; no per-image rescaling')
    fig.savefig(output/'regional_comparison.png',dpi=160);plt.close(fig)


def save_comparisons(examples,output):
    os.environ.setdefault('MPLCONFIGDIR',str(output/'.mplcache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory=output/'examples';directory.mkdir(exist_ok=True)
    for name,entry in examples.items():
        folder=directory/Path(name).stem;folder.mkdir(exist_ok=True)
        for label,array in entry.items():
            Image.fromarray((np.clip(array,0,1)*255).round().astype(np.uint8)).save(folder/(label+'.png'))
        recon=[label for label in entry if label not in ('ground_truth','measurement')]
        fig,axes=plt.subplots(2,max(2,len(recon)+2),figsize=(4*(len(recon)+2),7),squeeze=False)
        for ax in axes.flat: ax.axis('off')
        for ax,label in zip(axes[0],['ground_truth','measurement']+recon):
            ax.imshow(entry[label],cmap='gray',vmin=0,vmax=1);ax.set_title(label)
        for ax,label in zip(axes[1],recon):
            error=np.abs(entry[label]-entry['ground_truth'])
            Image.fromarray((np.clip(error,0,1)*255).round().astype(np.uint8)).save(folder/(label+'_absolute_error.png'))
            im=ax.imshow(error,cmap='magma',vmin=0,vmax=1);ax.set_title(label+' | absolute error');fig.colorbar(im,ax=ax,fraction=.04)
        fig.suptitle(name+' (fixed [0,1] scale)');fig.tight_layout();fig.savefig(folder/'comparison.png',dpi=120);plt.close(fig)
        # These are LOCAL pixel crops, explicitly distinct from FOV categories.
        h,w=entry['ground_truth'].shape;side=min(h,w)//4
        boxes={'local_center':(h//2-side//2,w//2-side//2), 'local_edge':(h//2-side//2,0),'local_corner':(0,0)}
        for label,array in entry.items():
            for crop,(y,x) in boxes.items():
                Image.fromarray((np.clip(array[y:y+side,x:x+side],0,1)*255).round().astype(np.uint8)).save(folder/(label+'_'+crop+'.png'))


def evaluate(runs,data_root,output,device,max_per_position=0,save_examples=4,psf_ablation=True,timing_repeats=20):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()): raise ValueError('Analysis directory must be empty')
    configs=[]
    for label,directory in runs:
        if not label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in label):
            raise ValueError('Use simple unique run labels')
        configs.append((label,Path(directory),json.loads((Path(directory)/'args.json').read_text())))
    if len({label for label,_,_ in configs})!=len(configs): raise ValueError('Duplicate run labels')
    reference=configs[0][2]
    fair_keys=('image_size','metadata_sha256','calibration_sha256','holdout_positions','exclude_calibration','lr','batch_size','epochs','seed','max_train_batches','max_val_batches','lambda_L1','lambda_L2','load_path')
    if any(any(c[k]!=reference[k] for k in fair_keys) or c.get('calibration_cache_sha256')!=reference.get('calibration_cache_sha256') for _,_,c in configs):
        raise ValueError('Runs differ in data/splits/training budget; primary paired comparison rejected')
    rows,fingerprint=load_records(data_root,reference['image_size'])
    if fingerprint!=reference['metadata_sha256']: raise ValueError('Evaluation metadata differs from training')
    selected=[];counts={}
    for row in rows:
        if row['Split']!='val':continue
        pid=row['PSF_ID']
        if max_per_position and counts.get(pid,0)>=max_per_position:continue
        selected.append(row);counts[pid]=counts.get(pid,0)+1
    dataset=PairDataset(selected,reference['image_size'])
    # One representative from each optical FOV region, before filling extras.
    example_ids=[];seen_regions=set()
    for index,row in enumerate(selected):
        from method2_data import fov_region
        region=fov_region(row)
        if region not in seen_regions:
            example_ids.append(index);seen_regions.add(region)
    example_ids=example_ids[:save_examples]
    examples={selected[i]['Filename']:{} for i in example_ids}
    metrics=[];timings={}
    for label,directory,config in configs:
        model=build_model(config).to(device).eval()
        compatible_weights(model,directory/'model.pt')
        calibration=PSFCalibration(config['calibration'],config['exclude_calibration'])
        source=Path(config['calibration'])
        actual_hash=hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else calibration.fingerprint
        if config.get('calibration_cache_sha256',actual_hash)!=actual_hash:
            raise ValueError('Calibration file changed since training')
        rotate={int(pid):int(calibration.ids[(i+1)%len(calibration.ids)]) for i,pid in enumerate(calibration.ids)}
        excluded=set(config['holdout_positions'])|set(config['exclude_calibration'])
        for index in range(len(dataset)):
            sample=dataset[index]
            image,target=sample['meas'][None].to(device),sample['im_gt'][None].to(device)
            batch={'psf_id':[sample['psf_id']],'sensor_xy':sample['sensor_xy'][None]}
            context=batch_context(model,calibration,batch,device)
            variants=['correct','shuffled','replaced'] if model.mode=='adaptive' and psf_ablation else ['correct']
            for variant in variants:
                current=context
                if variant!='correct':
                    wrong=rotate.get(sample['psf_id'],int(calibration.ids[0])) if variant=='shuffled' else int(calibration.ids[len(calibration.ids)//2])
                    current=calibration.local_context([wrong],device)
                with torch.inference_mode():
                    out=model(image,current).clamp(0,1);psnr,ssim=quality(out,target)
                metrics.append(dict(label=label,ablation=variant,filename=sample['filename'],PSF_ID=sample['psf_id'],region=sample['region'],
                                    reconstruction_training_position=sample['psf_id'] not in excluded,
                                    conditioning_calibrated=sample['psf_id'] in calibration.index,
                                    psnr=psnr.item(),ssim=ssim.item()))
                if variant=='correct' and index in example_ids:
                    entry=examples[sample['filename']]
                    entry.update(ground_truth=target[0,0].cpu().numpy(),measurement=image[0,0].cpu().numpy())
                    entry[label]=out[0,0].cpu().numpy()
            if index==0:
                timings[label]=benchmark(model,image,context,device,repeats=timing_repeats)
        del model
        if device.type=='cuda':torch.cuda.empty_cache()
    write_csv(output/'per_image_metrics.csv',metrics)
    summaries=[]
    for label in sorted({r['label'] for r in metrics}):
        for variant in sorted({r['ablation'] for r in metrics if r['label']==label}):
            for region in ['all','center','middle','edge','corner','heldout_reconstruction','seen_reconstruction']:
                subset=[r for r in metrics if r['label']==label and r['ablation']==variant and
                        (region=='all' or r['region']==region or
                         region=='heldout_reconstruction' and not r['reconstruction_training_position'] or
                         region=='seen_reconstruction' and r['reconstruction_training_position'])]
                if subset:summaries.append(dict(label=label,ablation=variant,region=region,count=len(subset),
                                                psnr=float(np.mean([r['psnr'] for r in subset])),ssim=float(np.mean([r['ssim'] for r in subset]))))
    write_csv(output/'regional_metrics.csv',summaries)
    gaps={}
    for label,_,_ in configs:
        values={r['region']:r['psnr'] for r in summaries if r['label']==label and r['ablation']=='correct'}
        gaps[label]=values.get('center',float('nan'))-values.get('edge',float('nan'))
    report=dict(timing=timings,center_minus_edge_psnr_db=gaps,samples=len(selected),subset_limit_per_position=max_per_position,
                filenames_sha256=hashlib.sha256('\n'.join(r['Filename'] for r in selected).encode()).hexdigest(),
                protocol='whole patches grouped by measured FOV position; SSIM valid 11x11 Gaussian sigma1.5; fixed [0,1]',
                spatial_generalization='Reconstruction holdouts differ from excluded conditioning calibrations. Existing measurements used the true PSFs in simulation.',
                configs={label:config for label,_,config in configs})
    (output/'report.json').write_text(json.dumps(report,indent=2))
    save_comparisons(examples,output);plot_regions(metrics,output)
    print('Saved paired metrics, PSF ablations, figures and synchronized timing:',output,flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='append',required=True,help='label=run_directory; repeat for baseline/adaptive/coordconv')
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',default='auto');p.add_argument('--max-per-position',type=int,default=0)
    p.add_argument('--save-examples',type=int,default=4);p.add_argument('--timing-repeats',type=int,default=20)
    p.add_argument('--no-psf-ablation',action='store_true')
    a=p.parse_args()
    if min(a.max_per_position,a.save_examples)<0 or a.timing_repeats<1:p.error('Invalid evaluation count')
    evaluate([item.split('=',1) for item in a.run],a.data_root,a.output_dir,choose_device(a.device),
             a.max_per_position,a.save_examples,not a.no_psf_ablation,a.timing_repeats)
