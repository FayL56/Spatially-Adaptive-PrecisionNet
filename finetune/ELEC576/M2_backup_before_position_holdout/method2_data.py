"""Metadata-driven pairs. Current generator is patchwise shift-invariant."""
import csv
import hashlib
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def load_records(root, image_size=(320, 320)):
    root = Path(root).resolve()
    metadata = root/'dataset_metadata.csv'
    with metadata.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        required = {'Filename', 'SourceFilename', 'CapturePath', 'GroundTruthPath', 'Split',
                    'PSF_ID', 'SensorX_px', 'SensorY_px', 'GridRow', 'GridColumn', 'Depth_um'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Required image/PSF metadata missing')
        rows = list(reader)
    seen, sources, source_ids = set(), {'train': set(), 'val': set()}, {}
    for row in rows:
        split, name = row['Split'], row['Filename']
        if split not in sources or float(row['Depth_um']) != 0 or name in seen:
            raise ValueError('Invalid split, depth, or duplicate filename')
        seen.add(name)
        sources[split].add(row['SourceFilename'])
        row['PSF_ID'] = int(row['PSF_ID'])
        parsed=re.fullmatch(r'gt_spatial(\d+)(?:_layer\d+)?_depth([+-]\d+)um_img(\d+)\.png',name)
        if not parsed or int(parsed[1])!=row['PSF_ID'] or int(parsed[2])!=0:
            raise ValueError('Filename and PSF/depth metadata disagree: '+name)
        image_id=int(parsed[3])
        if (image_id%10==0)!=(split=='val'):
            raise ValueError('Source-ID split differs from the generator protocol')
        if image_id in source_ids and source_ids[image_id]!=row['SourceFilename']:
            raise ValueError('Source filename differs across PSF positions')
        source_ids[image_id]=row['SourceFilename']
        row['SensorX_px'], row['SensorY_px'] = float(row['SensorX_px']), float(row['SensorY_px'])
        row['GridRow'], row['GridColumn'] = int(row['GridRow']), int(row['GridColumn'])
        if not np.isfinite([row['SensorX_px'], row['SensorY_px']]).all():
            raise ValueError('Non-finite sensor coordinates')
        for key, folder in [('CapturePath', split+'_capture_select'), ('GroundTruthPath', split+'_groundtruth_select')]:
            relative = Path(row[key].replace('\\', '/'))
            if relative.parts != (folder, name):
                raise ValueError('Unexpected image path: ' + str(relative))
            row[key] = root/relative
    if sources['train'] & sources['val']:
        raise ValueError('Train/validation source-image leakage')
    for split in sources:
        split_rows = [r for r in rows if r['Split'] == split]
        if not split_rows:
            raise ValueError('Empty split')
        expected = {r['Filename'] for r in split_rows}
        positions={r['PSF_ID'] for r in split_rows}
        for pid in positions:
            if {r['SourceFilename'] for r in split_rows if r['PSF_ID']==pid}!=sources[split]:
                raise ValueError('Incomplete source-image coverage at PSF position %d'%pid)
        for kind in ('capture', 'groundtruth'):
            actual = {p.name for p in (root/(split+'_'+kind+'_select')).glob('*.png')}
            if expected != actual:
                raise ValueError('Metadata/PNG mismatch: %s %s (%d missing, %d unlisted)' %
                                 (split, kind, len(expected-actual), len(actual-expected)))
        for key in ('CapturePath', 'GroundTruthPath'):
            with Image.open(split_rows[0][key]) as image:
                if image.size != tuple(reversed(image_size)) or image.mode != 'L':
                    raise ValueError('Requested %s but dataset has %s. Never silently resize; use the explicit correct --image-size.' %
                                     (image_size, image.size[::-1]))
    return rows, hashlib.sha256(metadata.read_bytes()).hexdigest()


def fov_region(row):
    # These are calibrated FIELD positions, not the borders of a local patch.
    r, c = row['GridRow'], row['GridColumn']
    if r in (1, 5) and c in (1, 5):
        return 'corner'
    if r in (1, 5) or c in (1, 5):
        return 'edge'
    return 'center' if (r, c) == (3, 3) else 'middle'


class PairDataset(Dataset):
    def __init__(self, records, image_size=(320, 320)):
        self.records, self.image_size = records, tuple(image_size)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        tensors = []
        for column in ('CapturePath', 'GroundTruthPath'):
            try:
                with Image.open(row[column]) as image:
                    if image.mode != 'L' or image.size[::-1] != self.image_size:
                        raise ValueError('Unexpected dtype/channels/shape')
                    array = np.array(image, dtype=np.float32)/255.0
                tensors.append(torch.from_numpy(array)[None])
            except Exception as exc:
                raise RuntimeError('Cannot decode '+str(row[column])) from exc
        # No extra flips/crops: MATLAB flipped the source BEFORE convolution,
        # leaving its selected PSF orientation and calibration identity intact.
        return {'meas': tensors[0], 'im_gt': tensors[1], 'psf_id': row['PSF_ID'],
                'sensor_xy': torch.tensor([row['SensorX_px'], row['SensorY_px']], dtype=torch.float32),
                'filename': row['Filename'], 'region': fov_region(row)}
