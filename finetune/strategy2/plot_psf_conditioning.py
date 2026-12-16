"""Measured calibration and spatial coefficient maps with explicit sensor axes."""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
from psf_calibration import PSFCalibration
from method2_model import PrecisionModel,compatible_weights


def plot(calibration_path,output,checkpoint=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(output/'.mplcache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c=PSFCalibration(calibration_path)
    data=np.log1p(c.psfs[:,0].numpy()*320**2)
    fig,axes=plt.subplots(5,5,figsize=(11,11))
    for i,(pid,grid,xy) in enumerate(zip(c.ids,c.grid,c.xy)):
        ax=axes[grid[0]-1,grid[1]-1]
        ax.imshow(data[i],cmap='magma',vmin=0,vmax=data.max())
        ax.set_title('PSF %d | X %.0f Y %.0f'%(pid,*xy),fontsize=8);ax.axis('off')
    fig.suptitle('25 measured in-focus PSFs; sensor X/Y in MATLAB 1-based pixels\nExisting alignment preserved; unit energy; log display')
    fig.tight_layout();fig.savefig(output/'measured_psf_grid.png',dpi=140);plt.close(fig)
    model=PrecisionModel('adaptive').eval()
    if checkpoint:compatible_weights(model,checkpoint)
    x0,y0=c.xy.min(0);x1,y1=c.xy.max(0)
    image_shape=(488,640);feature_shape=(61,80)
    affine=[[float((x1-x0)/639),0,float(x0)],[0,float((y1-y0)/487),float(y0)]]
    context,outside=c.field_context(affine,image_shape,feature_shape,'cpu',outside='nearest')
    with torch.inference_mode():maps=model.unet_model.psf_adapter.mixing_maps(context,feature_shape)[0].numpy()
    fig,axes=plt.subplots(2,4,figsize=(14,7),layout='constrained')
    deviations=maps-maps.mean((1,2),keepdims=True)
    amplitude=max(float(np.abs(deviations).max()),1e-8)
    for i,ax in enumerate(axes[0]):
        im=ax.imshow(maps[i],extent=[x0,x1,y1,y0],cmap='viridis',vmin=maps.min(),vmax=maps.max())
        ax.scatter(c.xy[:,0],c.xy[:,1],s=6,c='white');ax.set_title('Basis %d coefficient'%(i+1));ax.set_xlabel('Sensor X (px)')
    axes[0,0].set_ylabel('Sensor Y (px)');fig.colorbar(im,ax=axes[0].ravel().tolist(),shrink=.8,label='Actual coefficient')
    for i,ax in enumerate(axes[1]):
        delta=ax.imshow(deviations[i],extent=[x0,x1,y1,y0],cmap='coolwarm',vmin=-amplitude,vmax=amplitude)
        ax.scatter(c.xy[:,0],c.xy[:,1],s=6,c='black');ax.set_title('Basis %d: coefficient minus its spatial mean'%(i+1),fontsize=9);ax.set_xlabel('Sensor X (px)')
    axes[1,0].set_ylabel('Sensor Y (px)');fig.colorbar(delta,ax=axes[1].ravel().tolist(),shrink=.8,label='Spatial deviation (not rescaled coefficient)')
    source=Path(checkpoint).name if checkpoint else 'randomly initialized encoder'
    fig.suptitle('Interpolated PSF-feature maps | '+source+'\n%d outside-hull cells use explicit nearest; synthetic checkpoint is a mechanism demo, not real-data quality evidence'%outside,fontsize=10)
    fig.savefig(output/'psf_coefficient_maps.png',dpi=150);plt.close(fig)
    print('Saved measured PSFs and coefficient map figures:',output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calibration',type=Path,default=Path(__file__).with_name('calibration_infocus.npz'))
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--checkpoint',type=Path)
    a=p.parse_args();plot(a.calibration,a.output_dir,a.checkpoint)
