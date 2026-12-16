"""In-focus PSFs and explicit MATLAB-1-based sensor-space interpolation.

Inverse-distance interpolation of encoded PSF features is smooth between the
measured points and exact at each point. Convex-hull extrapolation is explicit.
The portable NPZ export avoids MATLAB/SciPy dependencies in the torch runtime.
"""
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch


def sensor_grid(affine, image_shape, feature_shape):
    """Affine maps zero-based image pixel centers (u,v,1) to sensor X/Y.

    Example: [[sx,0,x0],[0,sy,y0]], where x0,y0 are the MATLAB-1-based
    sensor coordinates of the top-left output pixel. Explicit negative steps
    represent flips; off-diagonal terms represent known rotations.
    """
    affine = np.asarray(affine, dtype=np.float64)
    if affine.shape != (2, 3) or not np.isfinite(affine).all():
        raise ValueError('A finite 2 x 3 image-to-sensor affine is required')
    h, w = image_shape
    fh, fw = feature_shape
    u = (np.arange(fw) + 0.5) * w / fw - 0.5
    v = (np.arange(fh) + 0.5) * h / fh - 0.5
    xx, yy = np.meshgrid(u, v)
    return np.stack([xx, yy, np.ones_like(xx)], -1) @ affine.T


def convex_hull(points):
    points = sorted(set(map(tuple,np.asarray(points,dtype=np.float64))))
    def cross(o,a,b): return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    def half(sequence):
        out=[]
        for point in sequence:
            while len(out)>=2 and cross(out[-2],out[-1],point)<=0: out.pop()
            out.append(point)
        return out
    hull=np.array(half(points)[:-1]+half(points[::-1])[:-1])
    if len(hull)<3: raise ValueError('At least three noncollinear calibration points are required')
    return hull


def interpolation(points, queries, outside='error'):
    points, queries = np.asarray(points,dtype=np.float64), np.asarray(queries,dtype=np.float64)
    shape = queries.shape[:-1]
    flat = queries.reshape(-1, 2)
    hull=convex_hull(points)
    inside=np.ones(len(flat),dtype=bool)
    for a,b in zip(hull,np.roll(hull,-1,axis=0)):
        inside &= (b[0]-a[0])*(flat[:,1]-a[1])-(b[1]-a[1])*(flat[:,0]-a[0]) >= -1e-6
    outside_mask=~inside
    if outside not in ('error', 'nearest'):
        raise ValueError('outside must be error or nearest')
    if outside_mask.any() and outside == 'error':
        raise ValueError('%d queries outside calibrated convex hull; use an explicit nearest policy or smaller ROI' % outside_mask.sum())
    distance=((flat[:,None,:]-points[None,:,:])**2).sum(-1)
    weights=1/np.maximum(distance,1e-12)
    exact=distance.min(1)<1e-10
    weights[exact]=np.eye(len(points))[distance[exact].argmin(1)]
    if outside_mask.any():
        weights[outside_mask]=np.eye(len(points))[distance[outside_mask].argmin(1)]
    weights /= weights.sum(1, keepdims=True)
    return weights.reshape(*shape,len(points)), int(outside_mask.sum())


class PSFCalibration:
    def __init__(self, folder, exclude_ids=()):
        source = Path(folder)
        if source.suffix.lower()=='.npz':
            with np.load(source,allow_pickle=False) as file: data=dict(file)
            ids=data['position_id'].ravel().astype(int)
            psfs=np.moveaxis(data['psfs'],-1,0).astype(np.float32)
            xy=np.stack([data['center_x'].ravel(),data['center_y'].ravel()],-1)
            grid=data['grid'].tolist()
            fingerprint=str(data['source_sha256'].item())
        else:
            from scipy.io import loadmat
            mat=source/'mat_0um.mat'
            data=loadmat(mat)
            ids=data['position_id'].ravel().astype(int)
            psfs=np.moveaxis(data['psfs'],-1,0).astype(np.float32)
            xy=np.stack([data['center_x'].ravel(),data['center_y'].ravel()],-1)
            rows=list(csv.DictReader((source/'center_diagnostics.csv').open(newline='')))
            rows={int(r['Position']):r for r in rows if float(r['Depth_um'])==0}
            gx=sorted({float(r['ExpectedX']) for r in rows.values()})
            gy=sorted({float(r['ExpectedY']) for r in rows.values()})
            grid=[]
            for i,pid in enumerate(ids):
                r=rows[pid]
                if not np.allclose(xy[i],[float(r['DetectedX']),float(r['DetectedY'])],atol=1e-6,rtol=0):
                    raise ValueError('Calibration coordinate mismatch: %d'%pid)
                grid.append((gy.index(float(r['ExpectedY']))+1,gx.index(float(r['ExpectedX']))+1))
            fingerprint=hashlib.sha256(mat.read_bytes()+(source/'center_diagnostics.csv').read_bytes()).hexdigest()
        if float(np.asarray(data['depth_um']).squeeze()) != 0:
            raise ValueError('Only depth 0 is supported')
        if len(ids) != 25 or len(set(ids)) != 25:
            raise ValueError('Expected the 25 unique measured PSFs')
        if not np.isfinite(psfs).all() or not np.isfinite(xy).all() or psfs.shape != (25, 320, 320):
            raise ValueError('Invalid measured PSF arrays')
        # Existing peak-centered crops are preserved, with no invented shifts.
        # Their saved optical origin is MATLAB (160,160), zero-based (159,159).
        psfs = np.maximum(psfs, 0)
        energies = psfs.sum((1, 2), keepdims=True)
        if (energies <= 0).any():
            raise ValueError('Zero PSF energy')
        psfs /= energies
        unknown = set(exclude_ids) - set(ids.tolist())
        if unknown:
            raise ValueError('Unknown excluded calibration IDs: ' + str(unknown))
        keep = np.array([pid not in exclude_ids for pid in ids])
        self.ids, self.xy = ids[keep], xy[keep]
        self.grid = np.asarray(grid)[keep]
        self.psfs = torch.from_numpy(psfs[keep, None])
        self.index = {int(pid): i for i, pid in enumerate(self.ids)}
        self.origin_yx = (159, 159)
        self.fingerprint = fingerprint

    def local_context(self, ids, device, interpolate_missing=False, queries=None):
        ids = [int(x) for x in ids]
        if all(pid in self.index for pid in ids):
            psfs = self.psfs[[self.index[pid] for pid in ids]].to(device)
            return {'psfs': psfs[:, None]}
        if not interpolate_missing or queries is None:
            raise ValueError('Missing optical calibration for requested IDs; explicit interpolation and coordinates required')
        weights, _ = interpolation(self.xy, np.asarray(queries).reshape(-1, 1, 1, 2))
        return {'psfs': self.psfs[None].expand(len(ids), -1, -1, -1, -1).to(device),
                'weights': torch.as_tensor(weights, dtype=torch.float32, device=device)}

    def field_context(self, affine, image_shape, feature_shape, device, outside='error'):
        queries = sensor_grid(affine, image_shape, feature_shape)
        weights, count = interpolation(self.xy, queries, outside)
        return {'psfs': self.psfs[None].to(device),
                'weights': torch.as_tensor(weights[None], dtype=torch.float32, device=device)}, count
