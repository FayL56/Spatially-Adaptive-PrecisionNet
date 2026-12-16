"""Export unchanged measured in-focus PSFs/coordinates to portable NumPy format."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
from scipy.io import loadmat


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path(__file__).with_name('calibration_infocus.npz'))
    a=p.parse_args()
    data=loadmat(a.source/'mat_0um.mat')
    diagnostics=a.source/'center_diagnostics.csv'
    with diagnostics.open(newline='') as stream:
        rows={int(r['Position']):r for r in csv.DictReader(stream) if float(r['Depth_um'])==0}
    gx=sorted({float(r['ExpectedX']) for r in rows.values()});gy=sorted({float(r['ExpectedY']) for r in rows.values()})
    grid=[]
    for i,pid in enumerate(data['position_id'].ravel()):
        row=rows[int(pid)]
        assert np.allclose([data['center_x'].ravel()[i],data['center_y'].ravel()[i]],
                           [float(row['DetectedX']),float(row['DetectedY'])],atol=1e-6,rtol=0)
        grid.append([gy.index(float(row['ExpectedY']))+1,gx.index(float(row['ExpectedX']))+1])
    fingerprint=hashlib.sha256((a.source/'mat_0um.mat').read_bytes()+diagnostics.read_bytes()).hexdigest()
    payload={k:data[k] for k in ('psfs','position_id','center_x','center_y','depth_um')}
    payload.update(grid=np.asarray(grid),source_sha256=np.array(fingerprint))
    # No resampling, new centering, quantization, or change to optical data.
    np.savez_compressed(a.output,**payload)
    print('Saved 25 original in-focus PSFs and sensor coordinates:',a.output)
