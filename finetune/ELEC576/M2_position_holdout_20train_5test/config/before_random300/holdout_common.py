"""Isolated helpers; original M2 modules, measured PSFs and images are read-only."""
import os
import sys
import csv
import json
import random
import hashlib
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CFG_PATH = HERE/'training_config.json'
CFG = json.loads(CFG_PATH.read_text())
SOURCE = Path(CFG['original_source'])
BACKUP = Path(CFG['backup_root'])
SHARED = HERE.parent
PROJECT = SHARED.parent.parent
if CFG['device'].startswith('cuda'):
    # Pin the physical first GPU, even if another shell previously hid GPU 0.
    os.environ['CUDA_VISIBLE_DEVICES'] = CFG['physical_gpu_uuid']
dll = Path(sys.executable).parent/'Library/bin'
DLL_HANDLE = os.add_dll_directory(str(dll)) if dll.is_dir() else None
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, str(SOURCE))
from method2_model import build_model, compatible_weights
from psf_calibration import PSFCalibration
from method2_data import PairDataset

HOLDOUT = {tuple(p) for p in CFG['holdout_grid']}
HELD_IDS = set(CFG['holdout_psf_ids'])


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader(); w.writerows(rows)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_save(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    os.replace(temp, path)


def save_weights(path, value):
    path = Path(path)
    assert HERE in path.resolve().parents, 'Writes must stay inside the isolated experiment'
    temp = path.with_suffix('.tmp')
    torch.save(value, temp); os.replace(temp, path)


def fingerprint():
    files = [CFG_PATH, Path(CFG['train_manifest']), Path(CFG['val_manifest']),
             Path(CFG['metadata']), Path(CFG['calibration']), Path(CFG['b0_checkpoint'])]
    files += sorted(HERE.glob('*.py'))
    return hashlib.sha256(json.dumps({str(p):sha(p) for p in files}, sort_keys=True).encode()).hexdigest()


def verify_protected():
    for path, expected in json.loads((HERE/'config/protected_inputs.json').read_text()).items():
        if sha(path) != expected:
            raise RuntimeError('Protected input changed: '+path)
    manifest = json.loads((BACKUP/'backup_manifest.json').read_text(encoding='utf-8-sig'))
    for row in manifest:
        rel = Path(row['RelativePath'].replace('\\','/'))
        for parent in [SOURCE, BACKUP]:
            if sha(parent/rel).upper() != row['SHA256'].upper():
                raise RuntimeError('Backup/original verification failed: '+str(parent/rel))


def seed():
    random.seed(CFG['seed']); np.random.seed(CFG['seed']); torch.manual_seed(CFG['seed'])
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(CFG['seed'])
    torch.backends.cudnn.benchmark = False


def position(r):
    return int(r['GridRow']), int(r['GridColumn'])


def records():
    train, val = read_csv(CFG['train_manifest']), read_csv(CFG['val_manifest'])
    assert len(train) == 43860 and len(val) == 6075
    assert len({r['SourceFilename'] for r in train}) == 2193
    assert len({r['SourceFilename'] for r in val}) == 243
    assert len({position(r) for r in train}) == 20
    assert {position(r) for r in train}.isdisjoint(HOLDOUT)
    assert (1,1) in {position(r) for r in train}
    assert not ({r['SourceFilename'] for r in train}&{r['SourceFilename'] for r in val})
    metadata = {r['Filename']:r for r in read_csv(CFG['metadata'])}
    calibration = PSFCalibration(CFG['calibration'])
    assert set(calibration.ids.tolist()) == set(range(1,26))
    for split, rows in [('train',train),('val',val)]:
        for r in rows:
            assert r['Root'] == 'infocus' and r['Split'] == split and float(r['Depth_um']) == 0
            assert bool(int(r['Heldout'])) == (position(r) in HOLDOUT)
            assert int(r['PSF_ID']) == (position(r)[0]-1)*5+position(r)[1]
            match = metadata[r['Filename']]
            for key in ['SourceFilename','CapturePath','GroundTruthPath','PSF_ID','GridRow','GridColumn','SensorX_px','SensorY_px','Depth_um']:
                assert str(r[key]) == str(match[key]), (r['Filename'], key)
            r['PSF_ID'] = int(r['PSF_ID'])
            r['GridRow'], r['GridColumn'] = position(r)
            r['SensorX_px'],r['SensorY_px'] = float(r['SensorX_px']),float(r['SensorY_px'])
            i = calibration.index[r['PSF_ID']]
            assert np.array_equal(calibration.grid[i], position(r))
            assert np.allclose(calibration.xy[i],[r['SensorX_px'],r['SensorY_px']],atol=1e-6,rtol=0)
            for key in ['CapturePath','GroundTruthPath']:
                rel = Path(r[key].replace('\\','/'))
                assert not rel.is_absolute() and '..' not in rel.parts
                r[key] = Path(CFG['dataset_root'])/rel
                assert r[key].is_file(), r[key]
    select = [r for r in val if int(r['Heldout']) == 0]
    assert len(select) == 4860 and len(val)-len(select) == 1215
    for rows in [train,val]:
        for pid in {r['PSF_ID'] for r in rows}:
            assert len([r for r in rows if r['PSF_ID']==pid]) == (2193 if rows is train else 243)
    return train, select, val, calibration


def initialize():
    seed()
    model = build_model(CFG['architecture'])
    missing = compatible_weights(model, Path(CFG['b0_checkpoint']))
    expected = sorted(k for k in model.state_dict() if k.startswith('unet_model.psf_adapter.'))
    assert sorted(missing) == expected and expected
    baseline_cfg = dict(CFG['architecture'], mode='baseline')
    baseline = build_model(baseline_cfg)
    baseline.load_state_dict(torch.load(CFG['b0_checkpoint'], map_location='cpu', weights_only=True), strict=True)
    adapter = model.unet_model.psf_adapter
    assert float(adapter.gate.detach()) == 0
    return model, baseline, {'b0_sha256':sha(CFG['b0_checkpoint']),
                            'missing_new_adapter_keys':missing,'unexpected_keys':[],
                            'all_backbone_parameters_loaded':True,'resume_from_prior_M2':False}


def optimizer_for(model):
    backbone, adaptive = [], []
    for name, value in model.named_parameters():
        (adaptive if name.startswith('unet_model.psf_adapter.') else backbone).append(value)
    assert backbone and adaptive and CFG['optimizer']=='Adam' and CFG['schedule']=='constant'
    return torch.optim.Adam([{'params':backbone,'lr':CFG['lr_backbone'],'name':'backbone'},
                             {'params':adaptive,'lr':CFG['lr_adaptive'],'name':'adaptive'}])


def loss(pred, gt):
    return (pred-gt).square().mean()+.2*(pred-gt).abs().mean()


def context(calibration, batch, device, training=False):
    ids = [int(i) for i in batch['psf_id']]
    if training: assert not (set(ids)&HELD_IDS), 'Held-out PSF used in optimizer step'
    # Exact measured PSF per sample; no interpolation and no depth input.
    return calibration.local_context(ids, device, interpolate_missing=False)


def ready(name):
    path = HERE/'reports'/(name+'_status.json')
    if not path.exists(): raise RuntimeError('Run the explicit '+name+' phase first')
    state = json.loads(path.read_text())
    assert state['passed'] and state['fingerprint'] == fingerprint(), 'Inputs/code changed; repeat checks'
    verify_protected()
    return state
