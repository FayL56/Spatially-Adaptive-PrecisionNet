"""PSF CNN -> interpolated features -> spatial depthwise basis mixing.

Context PSFs: (B,N,1,Hpsf,Wpsf), unit-energy and peak-aligned.
Optional interpolation weights: (B,Hc,Wc,N), sensor-space mapping
prepared by psf_calibration.py. Omit them for one constant PSF per patch.
"""
import torch
from torch import nn
import torch.nn.functional as F


class PSFEncoder(nn.Module):
    def __init__(self, hidden=16, input_size=64):
        super().__init__()
        if hidden < 4 or input_size < 16:
            raise ValueError('PSF hidden >= 4 and input_size >= 16 required')
        self.input_size = input_size
        self.cnn = nn.Sequential(nn.Conv2d(1, 8, 5, stride=2, padding=2), nn.SiLU(),
                                 nn.Conv2d(8, hidden, 3, stride=2, padding=1), nn.SiLU(),
                                 nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
                                 nn.Linear(hidden * 16, hidden), nn.SiLU())

    def forward(self, psfs):
        if psfs.ndim != 5 or psfs.shape[2] != 1 or not torch.isfinite(psfs).all():
            raise ValueError('Expected finite PSFs (B,N,1,H,W)')
        b, n = psfs.shape[:2]
        x = psfs.flatten(0, 1).clamp_min(0)
        energy = x.sum((-2, -1), keepdim=True)
        if (energy <= 0).any():
            raise ValueError('Empty PSF')
        x = x / energy
        x = F.interpolate(x, (self.input_size, self.input_size), mode='area')
        x = x / x.sum((-2, -1), keepdim=True).clamp_min(1e-12)
        # Fixed, shape-aware dynamic-range compression; no coordinates enter CNN.
        x = torch.log1p(x * self.input_size**2)
        return self.cnn(x).reshape(b, n, -1)


class PSFAdaptiveConv(nn.Module):
    def __init__(self, channels, bases=4, hidden=16, psf_size=64, kernel_size=3,
                 pointwise=False):
        super().__init__()
        if bases < 2 or kernel_size % 2 != 1:
            raise ValueError('At least two bases and an odd kernel size required')
        self.channels, self.bases = channels, bases
        self.encoder = PSFEncoder(hidden, psf_size)
        self.coefficients = nn.Conv2d(hidden, bases, 1)
        # Output ordering is [channel, basis]; grouped conv never mixes channels.
        self.basis = nn.Conv2d(channels, channels * bases, kernel_size,
                               padding=kernel_size // 2, groups=channels, bias=False)
        nn.init.normal_(self.basis.weight, std=0.02)
        self.pointwise = nn.Conv2d(channels, channels, 1, bias=False) if pointwise else nn.Identity()
        if pointwise:
            nn.init.dirac_(self.pointwise.weight)
        # Exact identity when an old checkpoint is first loaded. Gate learns on
        # step one; basis/PSF encoder start receiving loss gradients thereafter.
        self.gate = nn.Parameter(torch.zeros(()))

    def mixing_maps(self, context, shape):
        latent = self.encoder(context['psfs'])
        if 'weights' in context:
            weights = context['weights']
            if weights.ndim != 4 or weights.shape[-1] != latent.shape[1]:
                raise ValueError('Interpolation weights must have shape (B,H,W,N)')
            if weights.shape[0] != latent.shape[0]:
                raise ValueError('Context batch mismatch')
            b,h,w,n = weights.shape
            field = torch.bmm(weights.reshape(b,h*w,n),latent).reshape(b,h,w,-1).permute(0,3,1,2)
        else:
            if latent.shape[1] != 1:
                raise ValueError('Multiple PSFs require a calibrated interpolation map')
            field = latent[:, 0, :, None, None]
        field = F.interpolate(field, shape, mode='bilinear', align_corners=False)
        return self.coefficients(field).softmax(dim=1)

    def forward(self, features, context):
        if context is None:
            raise ValueError('Adaptive mode requires PSF conditioning')
        maps = self.mixing_maps(context, features.shape[-2:])
        if maps.shape[0] != features.shape[0]:
            raise ValueError('PSF/image batch mismatch')
        b, c, h, w = features.shape
        basis_outputs = self.basis(features).reshape(b, c, self.bases, h, w)
        mixed = (basis_outputs * maps[:, None]).sum(2)
        return features + self.gate * self.pointwise(mixed)
