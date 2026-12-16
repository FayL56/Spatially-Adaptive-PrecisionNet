"""Separate source-dependent linear forward prototype; never used by training.

For known object-to-sensor geometry and registered PSFs:
    y(s) = sum_i h_i * [w_i(u) x(u)](s), sum_i w_i(u)=1.
Weights belong to SOURCE locations u, not detector/output locations s.
This is not a validated forward model for the hardware. Current peak-normalized
PSFs do not establish absolute throughput, magnification, or detector response.
"""
import torch


def source_dependent_forward(image, psfs, weights, origin_yx):
    # image B,1,H,W; psfs N,1,Kh,Kw; weights N,H,W (partition of unity).
    if image.ndim!=4 or image.shape[1]!=1 or psfs.ndim!=4 or psfs.shape[1]!=1:
        raise ValueError('Expected single-channel image and PSFs')
    h,w=image.shape[-2:]; n,_,kh,kw=psfs.shape
    if weights.shape!=(n,h,w) or not torch.isfinite(weights).all() or (weights<0).any():
        raise ValueError('Invalid source weights')
    if not torch.allclose(weights.sum(0),torch.ones_like(weights[0]),atol=1e-5):
        raise ValueError('Source weights must sum to one')
    oy,ox=origin_yx
    if not (0<=oy<kh and 0<=ox<kw): raise ValueError('Invalid PSF origin')
    size=(h+kh-1,w+kw-1)
    result=torch.zeros_like(image)
    for i in range(n):
        object_spectrum=torch.fft.rfft2(image*weights[i],s=size)
        psf_spectrum=torch.fft.rfft2(psfs[i:i+1],s=size)
        full=torch.fft.irfft2(object_spectrum*psf_spectrum,s=size)
        result += full[...,oy:oy+h,ox:ox+w]
    return result
