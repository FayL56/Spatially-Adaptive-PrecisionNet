"""Inference with an explicit local PSF ID or a calibrated sensor affine."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from method2_model import build_model,compatible_weights
from psf_calibration import PSFCalibration,sensor_grid
from method2_metrics import quality,sensor_region_masks
from training_cuda1 import choose_device


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--image',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='auto')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--psf-id',type=int)
    group.add_argument('--sensor-affine',nargs=6,type=float,metavar=('A00','A01','X0','A10','A11','Y0'))
    p.add_argument('--outside',choices=['error','nearest'],default='error')
    p.add_argument('--ground-truth',type=Path,help='Optional already-registered uint8 grayscale reference for fixed-range metrics')
    a=p.parse_args();device=choose_device(a.device)
    if a.output.exists():raise ValueError('Output exists')
    config=json.loads((a.run/'args.json').read_text())
    model=build_model(config).to(device).eval();compatible_weights(model,a.run/'model.pt')
    with Image.open(a.image) as image:
        if image.mode!='L':raise ValueError('Supply a preprocessed uint8 grayscale image; no hidden channel conversion')
        array=np.array(image,dtype=np.float32)/255
    h,w=array.shape
    if h%8 or w%8:raise ValueError('H/W must be divisible by 8. Supply explicit preprocessed geometry; no hidden padding.')
    context=None;outside_count=0
    if model.mode=='adaptive':
        calibration=PSFCalibration(config['calibration'],config['exclude_calibration'])
        if a.psf_id is not None:context=calibration.local_context([a.psf_id],device)
        elif a.sensor_affine is not None:
            context,outside_count=calibration.field_context(np.array(a.sensor_affine).reshape(2,3),
                                                           (h,w),(h//8,w//8),device,a.outside)
        else:raise ValueError('Adaptive inference needs --psf-id for one-PSF patches or --sensor-affine for known field geometry')
    with torch.inference_mode():out=model(torch.from_numpy(array)[None,None].to(device),context).clamp(0,1)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray((out[0,0].cpu().numpy()*255).round().astype(np.uint8)).save(a.output)
    report=dict(run=str(a.run),mode=config['mode'],
        psf_id=a.psf_id,sensor_affine=a.sensor_affine,outside_policy=a.outside,outside_feature_queries=outside_count,
        note='Full-field adaptation is unvalidated on current one-PSF-per-patch training data.')
    if a.ground_truth:
        with Image.open(a.ground_truth) as gt:
            if gt.mode!='L' or gt.size!=(w,h):raise ValueError('Reference must be registered and match the image shape/type')
            target=torch.from_numpy(np.array(gt,dtype=np.float32)/255)[None,None].to(device)
        psnr,ssim=quality(out,target);report['global_metrics']=dict(psnr=psnr.item(),ssim=ssim.item())
        if a.sensor_affine:
            full=PSFCalibration(config['calibration'])
            masks=sensor_region_masks(sensor_grid(np.array(a.sensor_affine).reshape(2,3),(h,w),(h,w)),full.xy,full.grid)
            report['sensor_region_metrics']={key:dict(psnr=value[0].item(),ssim=value[1].item()) for key,value in quality(out,target,masks).items()}
    a.output.with_suffix(a.output.suffix+'.json').write_text(json.dumps(report,indent=2))
    print('Saved',a.output)
