"""Explicit phases only: prepare -> smoke -> train. Nothing auto-starts training."""
import argparse
import gc
import time
from copy import deepcopy
from holdout_common import *
from torch.utils.data import DataLoader


def prepare():
    verify_protected()
    train, select, val, cal = records()
    # Verify lossless optical export against the original calibration identity.
    source = Path(CFG['calibration_source'])
    with np.load(CFG['calibration'],allow_pickle=False) as archive:
        assert str(archive['source_sha256'].item()) == hashlib.sha256(
            (source/'mat_0um.mat').read_bytes()+(source/'center_diagnostics.csv').read_bytes()).hexdigest()
        assert np.array_equal(archive['position_id'].ravel(),cal.ids)
        assert archive['psfs'].shape == (320,320,25)
        import h5py
        for i,pid in enumerate(cal.ids):
            with h5py.File(source/('psf_depth_%02d.mat'%pid),'r') as f:
                depths=f['depth_um'][:].ravel(); j=np.flatnonzero(depths==0)
                assert len(j)==1
                measured=f['psfs'][int(j[0])].T
                assert np.array_equal(archive['psfs'][:,:,i],measured), 'PSF orientation/index mismatch'
                assert measured[159,159] == measured.max(), 'Measured optical origin is not at (160,160)'
    assert torch.isfinite(cal.psfs).all() and (cal.psfs>=0).all()
    assert torch.allclose(cal.psfs.sum((-1,-2)),torch.ones(25,1),atol=1e-5,rtol=0)
    # One example at each position: ensure valid PNGs and exact context mapping.
    samples=[]
    for pid in range(1,26):
        row=next(r for r in (val if pid in HELD_IDS else train) if r['PSF_ID']==pid)
        item=PairDataset([row])[0]
        assert item['meas'].shape==(1,320,320) and item['im_gt'].shape==(1,320,320)
        assert item['meas'].min()>=0 and item['meas'].max()<=1
        ctx=cal.local_context([pid],'cpu')
        assert torch.equal(ctx['psfs'][0,0],cal.psfs[cal.index[pid]])
        samples.append({'PSF_ID':pid,'GridRow':row['GridRow'],'GridColumn':row['GridColumn'],
                        'Heldout':pid in HELD_IDS,'SensorX_px':row['SensorX_px'],'SensorY_px':row['SensorY_px']})
    write_csv(HERE/'reports/psf_mapping_verification.csv',samples)
    original_config=json.loads((Path(CFG['original_run'])/'args.json').read_text())
    original=build_model(original_config).eval(); backed=build_model(original_config).eval()
    original.load_state_dict(torch.load(Path(CFG['original_run'])/'model.pt',map_location='cpu',weights_only=True),strict=True)
    backed.load_state_dict(torch.load(BACKUP/'saved_data/method2_adaptive_new/model.pt',map_location='cpu',weights_only=True),strict=True)
    fixed=torch.rand(1,1,320,320,generator=torch.Generator().manual_seed(0))
    ctx=cal.local_context([1],'cpu')
    with torch.inference_mode():
        a,b=original(fixed,ctx),backed(fixed,ctx)
    assert torch.equal(a,b), 'Backup checkpoint output mismatch'
    model,baseline,initialization=initialize();model.eval();baseline.eval()
    with torch.inference_mode(): delta=(model(fixed,ctx)-baseline(fixed)).abs().max().item()
    assert delta<=1e-6, 'Zero-gate identity against fresh random backbone failed'
    initialization['max_initial_output_delta_vs_random_backbone']=delta
    json_save(HERE/'reports/initialization_verification.json',initialization)
    json_save(HERE/'reports/prepare_status.json',{'passed':True,'fingerprint':fingerprint(),
        'train':len(train),'selection_val':len(select),'all_val':len(val),
        'backup_model_output_equal':True,'all25_measured_psfs_verified':True})
    print('PREPARE PASSED. No training was started.')


def smoke():
    ready('prepare');train,_,_,cal=records();device=torch.device(CFG['device'])
    model,_,_=initialize();model.to(device).train();optim=optimizer_for(model)
    rows=[next(r for r in train if r['PSF_ID']==p) for p in [1,2]]
    batch=next(iter(DataLoader(PairDataset(rows),batch_size=2,num_workers=0)))
    image,target=batch['meas'].to(device),batch['im_gt'].to(device)
    prior={k:v.detach().clone() for k,v in model.state_dict().items()}
    for step in range(2):
        optim.zero_grad(set_to_none=True)
        output=model(image,context(cal,batch,device,training=True));value=loss(output,target)
        assert torch.isfinite(value)
        value.backward()
        assert model.unet_model.psf_adapter.gate.grad is not None
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if step==1:
            assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.unet_model.psf_adapter.encoder.parameters())
        optim.step()
    assert any(not torch.equal(prior[k],v) for k,v in model.state_dict().items())
    model.eval()
    with torch.inference_mode(): expected=model(image,context(cal,batch,device)).clone()
    path=HERE/'checkpoints/smoke';path.mkdir(exist_ok=True)
    save_weights(path/'smoke_state.pt',model.state_dict())
    loaded=build_model(CFG['architecture']).to(device).eval()
    loaded.load_state_dict(torch.load(path/'smoke_state.pt',map_location=device,weights_only=True),strict=True)
    with torch.inference_mode(): actual=loaded(image,context(cal,batch,device))
    assert torch.equal(expected,actual), 'Smoke checkpoint reload differs'
    json_save(HERE/'reports/smoke_status.json',{'passed':True,'fingerprint':fingerprint(),
        'optimizer_steps':2,'training_psf_ids':[1,2],'heldout_optimizer_updates':0,
        'checkpoint_roundtrip_equal':True,'smoke_weights_used_for_main_training':False})
    print('SMOKE PASSED. Main training was not started; smoke weights are isolated.')


def validate(model,loader,cal,device):
    model.eval();total,n=0.,0
    with torch.inference_mode():
        for batch in loader:
            assert not (set(map(int,batch['psf_id']))&HELD_IDS)
            image,target=batch['meas'].to(device),batch['im_gt'].to(device)
            pred=model(image,context(cal,batch,device))
            total+=float(loss(pred,target))*len(image);n+=len(image)
    assert n==4860
    return total/n


def train(resume=False):
    ready('prepare');ready('smoke')
    assert CFG['depth_um']==0 and CFG['batch_size']==20 and CFG['seed']==0
    assert CFG['lambda_L2']==1 and CFG['lambda_L1']==.2 and CFG['augmentation']=='none'
    train_rows,select_rows,_,cal=records();device=torch.device(CFG['device'])
    model,_,initialization=initialize();model.to(device);optim=optimizer_for(model)
    generator=torch.Generator().manual_seed(CFG['seed'])
    loaders=[DataLoader(PairDataset(rows),batch_size=20,shuffle=(i==0),num_workers=CFG['workers'],
                        generator=generator if i==0 else None,pin_memory=device.type=='cuda')
             for i,rows in enumerate([train_rows,select_rows])]
    check=HERE/'checkpoints';last=check/'last.pt';log=HERE/'training_log.csv'
    start,global_steps,samples_seen,best,best_epoch=1,0,0,float('inf'),None
    config_hash=fingerprint()
    if resume:
        assert last.exists(), 'No isolated last.pt to resume; original M2 cannot be resumed'
        ck=torch.load(last,map_location='cpu',weights_only=False)
        assert ck['fingerprint']==config_hash
        model.load_state_dict(ck['model'],strict=True);optim.load_state_dict(ck['optimizer'])
        start=ck['epoch']+1;global_steps=ck['global_steps'];samples_seen=ck['samples_seen']
        best,best_epoch=ck['best_val_loss'],ck['best_epoch']
        torch.set_rng_state(ck['torch_rng']);np.random.set_state(ck['numpy_rng']);random.setstate(ck['python_rng'])
        generator.set_state(ck['loader_rng'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(ck['cuda_rng'])
        assert int(read_csv(log)[-1]['epoch'])==ck['epoch']
    else:
        assert not last.exists() and not log.exists() and not (check/'best_model.pt').exists(), 'Existing run: use --resume'
        json_save(HERE/'config/initialization.json',initialization)
    assert start<=CFG['epochs'], 'Requested training budget is already complete'
    def announce(message):
        print(message,flush=True)
        with (HERE/'logs/train.log').open('a',encoding='utf-8') as f:f.write(message+'\n')
    announce('RANDOM initialization; %d epochs; Adam LR %g; 20 positions; 0 um only; exact measured PSFs; %s'%
             (CFG['epochs'],CFG['lr'],device))
    for epoch in range(start,CFG['epochs']+1):
        model.train();tick=time.time();total,count=0.,0
        for step,batch in enumerate(loaders[0]):
            ids=set(map(int,batch['psf_id']));assert ids.isdisjoint(HELD_IDS)
            image,target=batch['meas'].to(device),batch['im_gt'].to(device)
            optim.zero_grad(set_to_none=True)
            prediction=model(image,context(cal,batch,device,training=True));value=loss(prediction,target)
            assert torch.isfinite(value), 'Non-finite training loss'
            value.backward();optim.step()
            global_steps+=1;samples_seen+=len(image);count+=len(image);total+=float(value.detach())*len(image)
            if step%200==0:announce('epoch %d step %d/%d loss %.6f'%(epoch,step,len(loaders[0]),value.item()))
        assert count==43860
        selection_loss=validate(model,loaders[1],cal,device)
        if selection_loss<best:
            best,best_epoch=selection_loss,epoch;save_weights(check/'best_model.pt',model.state_dict())
        if epoch%CFG['save_every']==0:save_weights(check/('epoch_%03d.pt'%epoch),model.state_dict())
        if epoch==CFG['epochs']:save_weights(check/'final_model.pt',model.state_dict())
        record={'epoch':epoch,'optimizer_steps':global_steps,'samples_seen':samples_seen,
                'train_loss':total/count,'seen_val_loss':selection_loss,'learning_rate':optim.param_groups[0]['lr'],
                'seconds':time.time()-tick,
                'selected_checkpoint':str(check/'best_model.pt'),'best_epoch':best_epoch}
        record['epoch_checkpoint'] = str(check/('epoch_%03d.pt'%epoch)) if epoch%CFG['save_every']==0 else ''
        with log.open('a',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(record))
            if epoch==1:w.writeheader()
            w.writerow(record)
        save_weights(last,{'epoch':epoch,'global_steps':global_steps,'samples_seen':samples_seen,
            'model':model.state_dict(),'optimizer':optim.state_dict(),'best_val_loss':best,'best_epoch':best_epoch,
            'fingerprint':config_hash,'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),
            'python_rng':random.getstate(),'loader_rng':generator.get_state(),
            'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None})
        json_save(HERE/'checkpoint_metadata.json',{'epoch':epoch,'global_steps':global_steps,'samples_seen':samples_seen,
            'best_epoch':best_epoch,'best_seen_val_loss':best,'selection':'0 um validation Heldout=0 only',
            'best_checkpoint':str(check/'best_model.pt'),'best_sha256':sha(check/'best_model.pt'),
            'final_checkpoint':str(check/'final_model.pt') if (check/'final_model.pt').exists() else None,
            'final_sha256':sha(check/'final_model.pt') if (check/'final_model.pt').exists() else None,
            'intermediate_checkpoints':[str(p) for p in sorted(check.glob('epoch_*.pt'))],
            'fingerprint':config_hash,'initialization':initialization,'complete':epoch==CFG['epochs']})
        announce(str(record))
    verify_protected()
    announce('TRAINING FINISHED. Evaluation is a separate explicit command; it was not started.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['prepare','smoke','train'])
    p.add_argument('--resume',action='store_true',help='Resume only this experiment/checkpoints/last.pt')
    args=p.parse_args()
    if args.resume and args.phase!='train':p.error('--resume applies to train only')
    if args.phase=='prepare':prepare()
    elif args.phase=='smoke':smoke()
    else:train(args.resume)
