"""Fixed [0,1] PSNR and local-window SSIM; no per-image renormalization."""
import torch
import torch.nn.functional as F
import numpy as np


def quality(prediction, target, masks=None):
    prediction, target = prediction.clamp(0, 1), target.clamp(0, 1)
    size, sigma = 11, 1.5
    x = torch.arange(size, device=prediction.device, dtype=prediction.dtype)-size//2
    g = torch.exp(-x.square()/(2*sigma*sigma)); g /= g.sum()
    kernel = (g[:,None]*g[None,:])[None,None]
    # Valid windows avoid padding artifacts. The map center is offset by 5 px.
    def mean(t): return F.conv2d(t, kernel)
    mu1, mu2 = mean(prediction), mean(target)
    var1 = (mean(prediction.square())-mu1.square()).clamp_min(0)
    var2 = (mean(target.square())-mu2.square()).clamp_min(0)
    covariance = mean(prediction*target)-mu1*mu2
    ssim_map = ((2*mu1*mu2+0.01**2)*(2*covariance+0.03**2) /
                ((mu1.square()+mu2.square()+0.01**2)*(var1+var2+0.03**2)))
    error = (prediction-target).square()
    if masks is None:
        return -10*error.mean((1,2,3)).clamp_min(1e-12).log10(), ssim_map.mean((1,2,3))
    output = {}
    for name, mask in masks.items():
        mask = mask.to(error.device).bool()
        if mask.sum() == 0 or mask[5:-5,5:-5].sum() == 0:
            continue
        mse = error[...,mask].mean(-1).squeeze(1)
        sm = ssim_map[...,mask[5:-5,5:-5]].mean(-1).squeeze(1)
        output[name] = (-10*mse.clamp_min(1e-12).log10(), sm)
    return output


def sensor_region_masks(sensor_xy, calibration_xy, calibration_grid):
    """Fixed nearest-calibration-cell FOV masks, shared across model modes.

    Pass the FULL calibration geometry even for a conditioning-calibration
    holdout. Coordinates label sensor-space FOV regions, not object space.
    Chunking avoids a full-frame H*W*25*2 temporary.
    """
    shape=sensor_xy.shape[:-1];flat=np.asarray(sensor_xy).reshape(-1,2)
    nearest=np.empty(len(flat),dtype=int)
    for start in range(0,len(flat),32768):
        distances=((flat[start:start+32768,None]-calibration_xy[None])**2).sum(-1)
        nearest[start:start+32768]=distances.argmin(1)
    rows,cols=calibration_grid[nearest].T
    edge_r=np.isin(rows,[1,5]);edge_c=np.isin(cols,[1,5])
    corner=edge_r&edge_c;edge=(edge_r|edge_c)&~corner;center=(rows==3)&(cols==3)
    masks={'center':center,'edge':edge,'corner':corner,'middle':~(center|edge|corner)}
    return {key:torch.as_tensor(value.reshape(shape)) for key,value in masks.items()}
