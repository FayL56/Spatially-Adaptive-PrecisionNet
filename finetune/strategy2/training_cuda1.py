"""Method 2: original PrecisionNet or one PSF-adaptive block, in-focus only.

Existing entry point and primary argument names retained. Default initialization
is random. Existing generated PNGs use one selected PSF per entire patch.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from method2_data import load_records, PairDataset
from method2_model import build_model, compatible_weights
from method2_metrics import quality
from psf_calibration import PSFCalibration

HERE = Path(__file__).resolve().parent


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--batch_size', '--batch-size', type=int, default=20)
    p.add_argument('--device', default='auto', help='auto, cpu, cuda:0, cuda:1; legacy 0/1/0,1 accepted (first visible index only)')
    p.add_argument('--load_path', '--load-path', type=Path, default=None, help='Optional initial weights, not automatic B0 loading')
    p.add_argument('--lambda_L1', '--lambda-l1', type=float, default=0.2)
    p.add_argument('--lambda_L2', '--lambda-l2', type=float, default=1.0)
    for name in ('DL1','DL2','RMS','SSIM'):
        p.add_argument('--lambda_'+name, type=float, default=0.0)
    p.add_argument('--save_checkponts', default='true', help='Legacy spelling; checkpoints remain required for these experiments')
    p.add_argument('--mode', choices=['baseline','adaptive','coordconv'], default='baseline')
    p.add_argument('--bases', type=int, default=4)
    p.add_argument('--placement', choices=['bottleneck','post_ppm','decoder_low'], default='bottleneck')
    p.add_argument('--psf-hidden', type=int, default=16)
    p.add_argument('--psf-size', type=int, default=64)
    p.add_argument('--pointwise', action='store_true')
    p.add_argument('--data-root', type=Path, default=HERE.parents[1]/'forwardModel/Training_Data/ELEC576_realPSF_center_infocus_coordinate')
    p.add_argument('--calibration', type=Path, default=HERE/'calibration_infocus.npz')
    p.add_argument('--image-size', nargs=2, type=int, default=[320,320], metavar=('H','W'))
    p.add_argument('--output-dir', type=Path, default=None)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--save-every', type=int, default=30)
    p.add_argument('--resume', type=Path)
    p.add_argument('--holdout-positions', nargs='*', type=int, default=[], help='Excluded from reconstruction training, still optically calibrated')
    p.add_argument('--exclude-calibration', nargs='*', type=int, default=[], help='PSFs removed from conditioning AND corresponding reconstruction training samples')
    p.add_argument('--max-train-batches', type=int, default=0)
    p.add_argument('--max-val-batches', type=int, default=0)
    a = p.parse_args()
    if min(a.epochs,a.batch_size,a.save_every) < 1 or a.lr <= 0 or min(a.workers,a.max_train_batches,a.max_val_batches,a.lambda_L1,a.lambda_L2) < 0:
        p.error('Invalid training parameters')
    if a.lambda_L1+a.lambda_L2 <= 0 or any(getattr(a,'lambda_'+n) for n in ('DL1','DL2','RMS','SSIM')):
        p.error('This first comparison retains MSE + L1 only; other legacy coefficients must be zero')
    if str(a.save_checkponts).lower() not in ('true','1'):
        p.error('Checkpoint saving is required; use a separate smoke-test output directory')
    if any(s < 16 or s % 8 for s in a.image_size):
        p.error('Image H/W must be >=16 and divisible by 8; images are never silently resized')
    if a.resume and a.load_path:
        p.error('--resume and --load_path are mutually exclusive')
    return a


def choose_device(name):
    if name == 'auto':
        name = ('cuda:1' if torch.cuda.device_count()>1 else 'cuda:0') if torch.cuda.is_available() else 'cpu'
    elif name[0].isdigit():
        name = 'cuda:'+name.split(',')[0]
    return torch.device(name)


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed); np.random.seed(seed)


def save_atomic(obj,path):
    temporary = path.with_name(path.name+'.tmp')
    torch.save(obj,temporary); os.replace(temporary,path)


def batch_context(model, calibration, batch, device):
    if model.mode != 'adaptive':
        return None
    return calibration.local_context(batch['psf_id'],device,
                                     interpolate_missing=True, queries=batch['sensor_xy'].numpy())


def run_epoch(model, loader, calibration, device, args, optimizer=None, limit=0):
    training = optimizer is not None
    model.train(training)
    total, count = np.zeros(4), 0
    with torch.set_grad_enabled(training):
        for index,batch in enumerate(loader):
            capture, target = batch['meas'].to(device), batch['im_gt'].to(device)
            context = batch_context(model,calibration,batch,device)
            if training: optimizer.zero_grad(set_to_none=True)
            out = model(capture,context)
            l1, l2 = (out-target).abs().mean(), (out-target).square().mean()
            loss = args.lambda_L1*l1+args.lambda_L2*l2
            if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
            if training:
                loss.backward(); optimizer.step()
            with torch.no_grad(): psnr,ssim = quality(out.detach(),target)
            n = len(capture)
            total += [loss.item()*n,l2.item()*n,psnr.sum().item(),ssim.sum().item()]; count += n
            if training and (index == 0 or (index+1)%100 == 0):
                print('batch %d/%d loss %.6f'%(index+1,len(loader),loss.item()),flush=True)
            if limit and index+1 >= limit: break
    if not count: raise ValueError('No batches processed')
    return dict(zip(['loss','mse','psnr','ssim'],(total/count).tolist()))


def main():
    a = get_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = choose_device(a.device)
    rows,metadata_hash = load_records(a.data_root,a.image_size)
    full = PSFCalibration(a.calibration)
    known = set(full.ids.tolist())
    excluded = set(a.holdout_positions) | set(a.exclude_calibration)
    if excluded-known: raise ValueError('Unknown held-out PSF IDs')
    # Match actual measured sensor coordinates, not a PSF index interpreted as pixels.
    for row in rows:
        if row['PSF_ID'] not in full.index or not np.allclose(
                [row['SensorX_px'],row['SensorY_px']],full.xy[full.index[row['PSF_ID']]],atol=1e-6,rtol=0):
            raise ValueError('Dataset and optical calibration disagree')
        if not np.array_equal([row['GridRow'],row['GridColumn']],full.grid[full.index[row['PSF_ID']]]):
            raise ValueError('Dataset/calibration grid labels disagree')
    calibration = PSFCalibration(a.calibration,a.exclude_calibration)
    selected = {split:[r for r in rows if r['Split']==split and r['PSF_ID'] not in excluded] for split in ('train','val')}
    if not all(selected.values()): raise ValueError('Holdouts leave an empty training/selection split')
    config = {k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(metadata_sha256=metadata_hash, calibration_sha256=full.fingerprint,
                  calibration_cache_sha256=hashlib.sha256(a.calibration.read_bytes()).hexdigest() if a.calibration.is_file() else full.fingerprint,
                  simulation='one_psf_per_patch', preprocessing='uint8_div255_no_added_augmentation')
    output = (a.output_dir or HERE/'saved_data'/('method2_%s_seed%d'%(a.mode,a.seed))).resolve()
    config['output_dir'] = str(output)
    model = build_model(config).to(device)
    if a.load_path:
        missing = compatible_weights(model,a.load_path)
        print('Loaded compatible weights; newly initialized keys:',missing,flush=True)
    optimizer = torch.optim.Adam(model.parameters(),lr=a.lr)
    generator = torch.Generator().manual_seed(a.seed)
    start,best = 0,float('inf')
    if a.resume:
        checkpoint = torch.load(a.resume,map_location='cpu',weights_only=False)
        previous = checkpoint['config']
        config['load_path'] = previous['load_path']
        ignore = {'epochs','device','resume','load_path'}
        if any(config[k] != previous[k] for k in config if k not in ignore):
            raise ValueError('Resume configuration differs; use the original settings/output directory')
        if a.resume.resolve().parent != output: raise ValueError('Resume checkpoint must belong to output directory')
        with (output/'history.csv').open(newline='') as f: history = list(csv.DictReader(f))
        if not history or int(history[-1]['epoch']) != checkpoint['epoch']:
            raise ValueError('History/checkpoint mismatch; inspect the run before resuming')
        model.load_state_dict(checkpoint['model']); optimizer.load_state_dict(checkpoint['optimizer'])
        start,best = checkpoint['epoch'],checkpoint['best_val_loss']
        random.setstate(checkpoint['python_rng']); np.random.set_state(checkpoint['numpy_rng'])
        torch.set_rng_state(checkpoint['torch_rng']); generator.set_state(checkpoint['loader_rng'])
        if device.type=='cuda' and checkpoint['cuda_rng'] is not None: torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    else:
        if output.exists() and any(output.iterdir()): raise ValueError('Output folder not empty; use --resume or a new directory')
        output.mkdir(parents=True,exist_ok=True)
        (output/'args.json').write_text(json.dumps(config,indent=2))
    if start>=a.epochs: raise ValueError('--epochs must exceed the completed epoch')
    (output/'args.json').write_text(json.dumps(config,indent=2))
    loaders = {s:DataLoader(PairDataset(r,a.image_size),batch_size=a.batch_size,shuffle=s=='train',
                           num_workers=a.workers,worker_init_fn=seed_worker,generator=generator,
                           pin_memory=device.type=='cuda') for s,r in selected.items()}
    print('Mode %s | depth 0 | train %d | seen-position selection val %d | %s'%(a.mode,len(selected['train']),len(selected['val']),device),flush=True)
    print('Initialization:', 'own-run resume' if a.resume else 'explicit weights' if a.load_path else 'RANDOM',flush=True)
    if a.max_train_batches or a.max_val_batches: print('SMOKE TEST: subset metrics only',flush=True)
    for epoch in range(start+1,a.epochs+1):
        tick=time.time()
        train=run_epoch(model,loaders['train'],calibration,device,a,optimizer,a.max_train_batches)
        val=run_epoch(model,loaders['val'],calibration,device,a,limit=a.max_val_batches)
        if val['loss']<best:
            best=val['loss']; save_atomic(model.state_dict(),output/'model.pt')
        save_atomic(model.state_dict(),output/'model_noval.pt')
        if epoch%a.save_every==0 or epoch==a.epochs: save_atomic(model.state_dict(),output/('model_epoch_%d.pt'%epoch))
        line={'epoch':epoch,'seconds':time.time()-tick}
        line.update({'train_'+k:v for k,v in train.items()}); line.update({'val_'+k:v for k,v in val.items()})
        with (output/'history.csv').open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(line))
            if epoch==1: w.writeheader()
            w.writerow(line)
        save_atomic(dict(epoch=epoch,best_val_loss=best,model=model.state_dict(),optimizer=optimizer.state_dict(),config=config,
                         python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else None,loader_rng=generator.get_state()),output/'last.pt')
        print('epoch %d | train %.6f | val %.6f | PSNR %.2f SSIM %.4f | %.1fs'%
              (epoch,train['loss'],val['loss'],val['psnr'],val['ssim'],time.time()-tick),flush=True)


if __name__=='__main__': main()
