"""Short architecture/mapping/gradient/overfit checks; no full training launch."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from method2_model import PrecisionModel,compatible_weights
from method2_metrics import quality
from models.psf_adaptive import PSFAdaptiveConv
from psf_calibration import PSFCalibration,interpolation,sensor_grid
from spatial_forward_prototype import source_dependent_forward
from method2_evaluate import benchmark,save_comparisons
from training_cuda1 import choose_device


def synthetic_psfs(device):
    y,x=torch.meshgrid(torch.arange(17,device=device)-8,torch.arange(17,device=device)-8,indexing='ij')
    kernels=torch.stack([torch.exp(-(x.square()/16+y.square()/2)),torch.exp(-(x.square()/2+y.square()/16))])
    return (kernels/kernels.sum((1,2),keepdim=True))[:,None]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--calibration',type=Path,default=Path(__file__).with_name('calibration_infocus.npz'))
    p.add_argument('--original-model',type=Path,help='Untouched original resunet_vb2.py for exact baseline check')
    p.add_argument('--device',default='auto');p.add_argument('--overfit-steps',type=int,default=60)
    a=p.parse_args();device=choose_device(a.device);torch.set_num_threads(2)
    if a.output_dir.exists() and any(a.output_dir.iterdir()):raise ValueError('Use an empty output directory')
    a.output_dir.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(a.output_dir/'.mplcache'))
    torch.manual_seed(42);np.random.seed(42)
    calibration=PSFCalibration(a.calibration)
    checks={}
    def record(name,value=True):
        checks[name]=value;print('PASS:',name,value,flush=True)
    assert torch.allclose(calibration.psfs.sum((-2,-1)),torch.ones(25,1),atol=2e-6)
    record('25_normalized_psfs')
    weights,count=interpolation(calibration.xy,calibration.xy)
    assert count==0 and np.allclose(weights,np.eye(25),atol=1e-6)
    record('interpolation_exact_at_measured_sensor_coordinates')
    try: interpolation(calibration.xy,np.array([[-1000,-1000]]))
    except ValueError:record('outside_calibration_rejected')
    else:raise AssertionError('Missing outside-hull protection')
    w,n=interpolation(calibration.xy,np.array([[-1000,-1000]]),'nearest')
    assert n==1 and np.isclose(w.sum(),1)
    record('explicit_nearest_outside_policy')
    reduced=PSFCalibration(a.calibration,exclude_ids=[13])
    query=calibration.xy[calibration.index[13]][None]
    heldout=reduced.local_context([13],device,interpolate_missing=True,queries=query)
    assert 13 not in reduced.index and heldout['psfs'].shape[1]==24
    assert torch.allclose(heldout['weights'].sum(-1),torch.ones(1,1,1,device=device))
    record('withheld_calibration_uses_only_remaining_24_psfs')
    affine=np.array([[2.,0.,1221.],[0.,3.,493.]])
    q=sensor_grid(affine,(32,48),(4,6))
    assert np.allclose(q[0,0],[1228,503.5])
    # Crop x=4,y=6 on a sensor image, then resize by 2 and horizontally flip.
    native=np.array([[1.,0.,1221.],[0.,1.,493.]])
    transformed=np.array([[-2.,0.,1221+4+2*47],[0.,2.,493+6]])
    field=sensor_grid(transformed,(32,48),(32,48))
    assert np.allclose(field[0,0],[1319,499]) and np.allclose(field[-1,-1],[1225,561])
    record('explicit_crop_resize_flip_sensor_alignment')
    psfs=synthetic_psfs(device)
    ctx={'psfs':psfs[:,None]}
    module=PSFAdaptiveConv(4).to(device)
    features=torch.randn(2,4,8,12,device=device)
    maps=module.mixing_maps(ctx,(8,12))
    difference=(maps[0]-maps[1]).abs().max().item()
    assert difference>1e-8 and torch.allclose(maps.sum(1),torch.ones_like(maps[:,0]),atol=1e-6)
    record('coefficients_change_with_psf',difference)
    module(features,ctx).square().mean().backward()
    assert module.gate.grad is not None and module.gate.grad.abs()>0
    module.zero_grad();module.gate.data.fill_(0.1)
    module(features,ctx).square().mean().backward()
    assert module.basis.weight.grad.abs().sum()>0
    assert sum(p.grad.abs().sum() for p in module.encoder.parameters() if p.grad is not None)>0
    record('basis_and_psf_encoder_gradients_after_gate_opens')
    # Check spatially varying maps under calibrated coordinates.
    context,outside=calibration.field_context([[12,0,1800],[0,12,1200]],(32,48),(4,6),device)
    field_maps=module.mixing_maps(context,(4,6))
    assert field_maps.var((-2,-1)).max()>0
    record('spatial_coefficient_map',list(field_maps.shape))
    baseline=PrecisionModel('baseline').to(device).eval()
    if a.original_model:
        spec=importlib.util.spec_from_file_location('original_precisionnet',a.original_model)
        original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
        network=original.ResUnet_VB(channels=1,dim=16,out_dim=1,dim_mults=(1,2,4,8),resnet_block_groups=8).to(device).eval()
        network.load_state_dict(baseline.unet_model.state_dict(),strict=True)
        test=torch.rand(1,1,32,48,device=device)
        with torch.inference_mode():assert torch.equal(network(test),baseline(test))
        del network;record('baseline_exactly_matches_untouched_original')
    checkpoint=a.output_dir/'baseline_compatibility.pt';torch.save(baseline.state_dict(),checkpoint)
    for placement in ('bottleneck','post_ppm','decoder_low'):
        net=PrecisionModel('adaptive',location=placement).to(device).eval()
        missing=compatible_weights(net,checkpoint)
        assert missing and all('psf_adapter.' in key for key in missing)
        test=torch.rand(1,1,32,48,device=device)
        with torch.inference_mode():assert torch.equal(net(test,calibration.local_context([13],device)),baseline(test))
        record('zero_gate_baseline_compatibility_'+placement)
    for shape in ((320,320),(368,480)):
        test=torch.rand(1,1,*shape,device=device)
        with torch.inference_mode():assert net(test,calibration.local_context([13],device)).shape==test.shape
        record('image_shape_%dx%d'%shape)
    coord=PrecisionModel('coordconv').to(device).eval()
    with torch.inference_mode():assert coord(torch.rand(1,1,32,48,device=device)).shape==(1,1,32,48)
    record('existing_image_local_coordconv_runs')
    # Independent forward prototype: same PSFs reduce to a shift-invariant model.
    image=torch.rand(1,1,32,48,device=device)
    delta=torch.zeros(2,1,4,6,device=device);delta[:,0,1,2]=1
    partition=torch.rand(2,32,48,device=device);partition/=partition.sum(0)
    assert torch.allclose(source_dependent_forward(image,delta,partition,(1,2)),image,atol=5e-6)
    record('source_dependent_operator_even_kernel_alignment_and_partition')
    # Tiny two-image example; this is synthetic optimization, NOT evidence of
    # improved peripheral reconstruction on the experimental dataset.
    yy,xx=torch.meshgrid(torch.arange(64,device=device),torch.arange(64,device=device),indexing='ij')
    target=(0.15+0.5*((xx//8+yy//8)%2)+0.2*torch.sin(xx.float()/4)).clamp(0,1)[None,None].repeat(2,1,1,1)
    measurement=torch.cat([source_dependent_forward(target[i:i+1],psfs[i:i+1],torch.ones(1,64,64,device=device),(8,8)) for i in range(2)])
    histories={};trained={}
    initial=PrecisionModel('baseline').state_dict()
    for mode in ('baseline','adaptive'):
        model=PrecisionModel(mode).to(device)
        model.load_state_dict(initial,strict=mode=='baseline')
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
        history=[]
        for step in range(a.overfit_steps):
            model.train();optimizer.zero_grad(set_to_none=True)
            out=model(measurement,ctx if mode=='adaptive' else None)
            loss=(out-target).square().mean()+0.2*(out-target).abs().mean()
            loss.backward();optimizer.step();history.append(loss.item())
        assert history[-1]<history[0]*0.5
        model.eval();trained[mode]=model;histories[mode]=history
        torch.save(model.state_dict(),a.output_dir/(mode+'_synthetic.pt'))
        record('synthetic_overfit_'+mode,dict(first=history[0],last=history[-1],steps=a.overfit_steps))
    with torch.inference_mode():
        correct=trained['adaptive'](measurement,ctx)
        swapped=trained['adaptive'](measurement,{'psfs':ctx['psfs'].flip(0)})
        delta=(correct-swapped).abs().mean().item()
    record('fixed_measurement_psf_swap_output_mean_absolute_change',delta)
    assert delta>1e-8
    examples={'synthetic_example.png':dict(ground_truth=target[0,0].cpu().numpy(),measurement=measurement[0,0].cpu().numpy())}
    with torch.inference_mode():
        for mode,model in trained.items():examples['synthetic_example.png'][mode]=model(measurement,ctx if mode=='adaptive' else None)[0,0].cpu().numpy()
    save_comparisons(examples,a.output_dir)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for mode,history in histories.items():ax.plot(history,label=mode)
    ax.set(xlabel='Optimization step (two synthetic images)',ylabel='MSE + 0.2 L1',title='Synthetic overfit sanity test; not experimental validation')
    ax.legend();fig.tight_layout();fig.savefig(a.output_dir/'synthetic_overfit.png',dpi=150);plt.close(fig)
    # Same-hardware timing at BOTH requested and currently available resolutions.
    timings={}
    for shape in ((320,320),(368,480)):
        image=torch.rand(1,1,*shape,device=device)
        for mode in ('baseline','adaptive'):
            model=trained[mode]
            timings['%s_%dx%d'%(mode,*shape)]=benchmark(model,image,calibration.local_context([13],device) if mode=='adaptive' else None,device,repeats=10)
    context,_=calibration.field_context([[3,0,1700],[0,3,1000]],(368,480),(46,60),device)
    timings['adaptive_field_368x480']=benchmark(trained['adaptive'],image,context,device,repeats=10)
    psnr,ssim=quality(target,target)
    assert torch.allclose(ssim,torch.ones_like(ssim),atol=1e-6)
    record('fixed_range_metrics_identity',dict(psnr=psnr[0].item(),ssim=ssim[0].item()))
    from method2_metrics import sensor_region_masks
    xy=sensor_grid([[30,0,1200],[0,45,495]],(64,96),(64,96))
    masks=sensor_region_masks(xy,calibration.xy,calibration.grid)
    assert torch.equal(sum(mask.int() for mask in masks.values()),torch.ones(64,96,dtype=torch.int))
    regions=quality(torch.rand(1,1,64,96,device=device),torch.rand(1,1,64,96,device=device),masks)
    assert set(regions)==set(masks)
    record('full_frame_sensor_region_masks_partition_and_metrics')
    report=dict(checks=checks,benchmark=timings,synthetic_loss=histories,
                limitation='Synthetic demonstration only; real-data quality claims require full paired training and evaluation.')
    (a.output_dir/'sanity_report.json').write_text(json.dumps(report,indent=2))
    # Verify created checkpoint keys and figures can be read back.
    verify=PrecisionModel('adaptive').to(device);compatible_weights(verify,a.output_dir/'adaptive_synthetic.pt')
    from PIL import Image
    with Image.open(a.output_dir/'synthetic_overfit.png') as image:image.verify()
    print('All checks passed; checkpoints and figures verified:',a.output_dir,flush=True)


if __name__=='__main__':main()
