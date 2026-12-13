"""One frozen comparison DAG: cached inputs, causal numerical folds, matched FNOs."""
import argparse
import hashlib
import json
import os
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from neuralop.models import FNO
from neuralop.training import AdamW
from torch.utils.data import DataLoader, TensorDataset
from numerical_runtime import (NumericalPredictor, InterleavedNormalizer, interleave,
    check_interleaved, load_data, calc_error, save_predictor, configure_precision)
from numerical_splits import validate_split
from comparison_plan import plan_id


def write_json(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.json.part')
    temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)


def file_sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def receipt(folder, plan, files, **details):
    result={'status':'completed_verified','manifest_id':plan['manifest_id'],
        'job_id':os.environ.get('SLURM_JOB_ID'),'array_task':os.environ.get('SLURM_ARRAY_TASK_ID'),
        'artifacts':{str(Path(p).relative_to(folder)):{'sha256':file_sha(p),'bytes':Path(p).stat().st_size} for p in files},
        'code_sha256':{p.name:file_sha(p) for p in [Path(__file__),Path(__file__).with_name('numerical_runtime.py')]},**details}
    write_json(folder/'completion.json',result)


def completed(folder, plan, verify_hash=False):
    path=folder/'completion.json'
    if not path.exists(): return False
    data=json.loads(path.read_text())
    if data['manifest_id']!=plan['manifest_id']: raise ValueError('Existing output belongs to a different design')
    for name,attributes in data['artifacts'].items():
        path=folder/name
        if not path.exists() or path.stat().st_size!=attributes['bytes']: raise ValueError(f'Invalid cached artifact: {path}')
        if verify_hash and file_sha(path)!=attributes['sha256']: raise ValueError(f'Corrupt cached artifact: {path}')
    return True


def prepare(plan,root,data_path):
    folder=root/'prepare';folder.mkdir(parents=True,exist_ok=True)
    num,y,info=load_data(data_path)
    if info['sha256']!=plan['design']['dataset_sha256']: raise ValueError('Source dataset differs from frozen design')
    validate_split(info,plan['design']['outer_split'])
    with np.load(data_path,allow_pickle=False) as data:
        if data['X_goes'].shape!=(len(num),3,1,32,32) or data['X_goes_mask'].shape!=data['X_goes'].shape:
            raise ValueError('Unverified satellite schema')
        goes=interleave(data['X_goes'].reshape(-1,3,32,32),data['X_goes_mask'].reshape(-1,3,32,32))
        check_interleaved(goes,6)
        np.savez_compressed(folder/'inputs.npz',numerical=num.numpy(),goes=goes.numpy(),y=y.numpy(),
                            lat_grid=data['lat_grid'],lon_grid=data['lon_grid'])
    write_json(folder/'source.json',info)
    receipt(folder,plan,[folder/'inputs.npz',folder/'source.json'],source_sha256=info['sha256'],
            numerical_shape=list(num.shape),goes_shape=list(goes.shape),target_shape=list(y.shape),
            dataset_status='Original verified dataset; Veda final post-processing unavailable')


def read_inputs(root,kind,plan=None):
    with np.load(root/'prepare/inputs.npz',allow_pickle=False) as data:
        y=torch.from_numpy(data['y'])
        if kind=='numerical': x=torch.from_numpy(data['numerical'])
        elif kind=='satellite': x=torch.from_numpy(data['goes'])
        elif kind=='direct': x=torch.cat((torch.from_numpy(data['goes']),torch.from_numpy(data['numerical'])),1)
        elif kind=='overlay':
            if plan is None: raise ValueError('Overlay requires frozen fold provenance')
            goes=torch.from_numpy(data['goes']); overlays=torch.zeros(len(y),4,32,32);seen=set()
            for i in range(4):
                with np.load(root/f'fold-{i}/predictions.npz',allow_pickle=False) as pred:
                    ids=pred['indices'].tolist()
                    if ids!=plan['design']['folds'][i]['prediction_indices'] or str(pred['source_sha256'])!=plan['design']['dataset_sha256']:
                        raise ValueError('Overlay fold/source indices differ from plan')
                    if pred['horizons_hours'].tolist()!=[1,3]: raise ValueError('Wrong overlay horizon order')
                    check_interleaved(torch.from_numpy(pred['overlay_interleaved']),4)
                    if seen.intersection(ids): raise ValueError('Duplicate first-stage predictions')
                    seen.update(ids);overlays[ids]=torch.from_numpy(pred['overlay_interleaved'])
            x=torch.cat((goes,overlays),1)
        else: raise ValueError(kind)
    return x,y


def fit_model(plan,root,folder,kind,train_ids,val_ids,device,extra_metadata):
    """Same architecture, budget, optimizer, loss and selection rule for every fit."""
    fit_receipt=folder/'fit_complete.json'
    if fit_receipt.exists():
        previous=json.loads(fit_receipt.read_text())
        if previous['manifest_id']!=plan['manifest_id'] or file_sha(folder/'model.pt')!=previous['checkpoint_sha256']:
            raise ValueError('Cached fit provenance mismatch')
        return previous
    config=plan['design']['configuration'];x,y=read_inputs(root,kind,plan)
    channels=30 if kind=='numerical' else plan['design']['input_channels'][kind]
    check_interleaved(x[train_ids+val_ids],channels)
    tx,ty=x[train_ids].to(device),y[train_ids].to(device)
    vx,vy=x[val_ids].to(device),y[val_ids].to(device)
    inn=InterleavedNormalizer.fit(tx.cpu()).to(device);out=InterleavedNormalizer.fit(ty.cpu()).to(device)
    normalized=inn.transform(tx)
    if not torch.isfinite(normalized).all() or not torch.equal(normalized[:,1::2],tx[:,1::2]):
        raise ValueError('Invalid normalization or changed masks')
    if torch.any(normalized[:,0::2][tx[:,1::2]==0]!=0): raise ValueError('Missing placeholders shifted')
    torch.manual_seed(config['seed']);configure_precision()
    model_config={'n_modes':tuple(config['n_modes']),'in_channels':channels,'out_channels':4,
                  'hidden_channels':config['hidden_channels'],'positional_embedding':'grid'}
    model=FNO(**model_config).to(device);predictor=NumericalPredictor(model,inn,out,{})
    optimizer=AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=config['lr']*.01)
    loader=DataLoader(TensorDataset(tx,ty),batch_size=config['batch_size'],shuffle=True,
                      generator=torch.Generator().manual_seed(config['seed']))
    metadata={'manifest_id':plan['manifest_id'],'kind':kind,'run_kind':plan['design'].get('run_kind','comparison'),
        'dataset':json.loads((root/'prepare/source.json').read_text()),
        'train_indices':train_ids,'validation_indices':val_ids,'model_configuration':model_config,
        'configuration':config,'provisional':True,'horizons_hours':[1,3],'target_units':'mm',
        'mask_outputs':'unsupervised, excluded from physical predictions and scoring',
        'hardware':{'device':device,'gpu':torch.cuda.get_device_name() if device=='cuda' else None,
                    'job_id':os.environ.get('SLURM_JOB_ID'),'node':os.environ.get('SLURM_JOB_NODELIST')},**extra_metadata}
    best=float('inf');started=time.perf_counter();gradient=None;update=None;rows=[]
    with (folder/'history.jsonl').open('w') as log:
        for epoch in range(config['epochs']):
            model.train();total=0.;count=0
            for bx,by in loader:
                optimizer.zero_grad(set_to_none=True)
                loss=calc_error(y=out.transform(by),y_pred=model(inn.transform(bx)))
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                if gradient is None:
                    grads=[p.grad for p in model.parameters() if p.grad is not None]
                    if not all(torch.isfinite(g).all() for g in grads): raise FloatingPointError('Bad gradients')
                    gradient=float(torch.sqrt(sum(g.abs().square().sum() for g in grads)))
                    before=[p.detach().clone() for p in model.parameters()]
                optimizer.step()
                if update is None:
                    update=float(torch.sqrt(sum((p.detach()-b).abs().square().sum() for p,b in zip(model.parameters(),before))))
                    if gradient<=0 or update<=0: raise ValueError('No optimizer update')
                    del before
                    model.eval()
                    smoke_path=folder/'smoke.pt'
                    save_predictor(smoke_path,model,inn,out,model_config,metadata)
                    smoke=NumericalPredictor.load(smoke_path,device)
                    expected=predict(predictor,bx[:2],channels)
                    actual=predict(smoke,bx[:2],channels)
                    np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-5)
                    write_json(folder/'smoke.json',{'input_channels':channels,'output_maps':2,
                        'finite':bool(np.isfinite(actual).all()),'gradient_norm':gradient,
                        'parameter_update_norm':update,'reload_max_difference_mm':float(np.max(np.abs(actual-expected))),
                        'normalizer_fit_indices':train_ids,'masks_preserved':True,'missing_zeros_preserved':True})
                    smoke_path.unlink();del smoke;model.train()
                cells=int((by[:,1::2]>.5).sum());total+=loss.item()*cells;count+=cells
            lr=optimizer.param_groups[0]['lr'];scheduler.step();model.eval();val_sum=0.;val_count=0;predictions=[]
            with torch.no_grad():
                for lo in range(0,len(vx),config['batch_size']):
                    xx,yy=vx[lo:lo+config['batch_size']],vy[lo:lo+config['batch_size']]
                    z,physical=predictor.predict_interleaved(xx,channels)
                    cells=int((yy[:,1::2]>.5).sum());val_count+=cells
                    val_sum+=float(calc_error(y=out.transform(yy),y_pred=z))*cells
                    predictions.append(physical[:,0::2].cpu())
            score=val_sum/val_count
            row={'epoch':epoch+1,'train_normalized_mse':total/count,'validation_normalized_mse':score,
                 'lr':lr,'seconds':time.perf_counter()-started};rows.append(row)
            log.write(json.dumps(row)+'\n');log.flush()
            if score<best:
                best=score;metadata.update(selected_epoch=epoch+1,selection_metric='validation_normalized_mse',selection_loss=score,
                    validation_scope='earlier-training-only' if kind=='numerical' else 'outer-development')
                save_predictor(folder/'model.pt',model,inn,out,model_config,metadata,optimizer,scheduler)
                np.savez_compressed(folder/'validation-reference.npz',indices=val_ids,predictions_mm=torch.cat(predictions).numpy())
            if epoch==0 or (epoch+1)%25==0: print(json.dumps(row),flush=True)
    restored=NumericalPredictor.load(folder/'model.pt',device)
    with np.load(folder/'validation-reference.npz') as reference:
        reproduced=predict(restored,vx,channels,config['batch_size'])
        np.testing.assert_allclose(reproduced,reference['predictions_mm'],rtol=1e-5,atol=1e-5)
        delta=float(np.max(np.abs(reproduced-reference['predictions_mm'])))
    result={'manifest_id':plan['manifest_id'],'checkpoint_sha256':file_sha(folder/'model.pt'),
        'epochs':config['epochs'],'selected_epoch':restored.metadata['selected_epoch'],
        'training_seconds':time.perf_counter()-started,'gradient_norm':gradient,'parameter_update_norm':update,
        'parameter_count':sum(p.numel() for p in model.parameters()),'train_samples':len(train_ids),
        'validation_samples':len(val_ids),'validation_reload_max_difference_mm':delta,
        'hardware':metadata['hardware'],'first_epoch':rows[0],'last_epoch':rows[-1],
        'input_channels':channels,'physical_output_maps':2}
    write_json(fit_receipt,result);return result


@torch.no_grad()
def predict(model,x,channels,batch_size=8):
    model.model.eval();values=[]
    for lo in range(0,len(x),batch_size):
        _,physical=model.predict_interleaved(x[lo:lo+batch_size],channels)
        values.append(physical[:,0::2].cpu())
    return torch.cat(values).numpy()


def run_fold(plan,root,index,device):
    fold=plan['design']['folds'][index];folder=root/fold['id'];folder.mkdir(parents=True,exist_ok=True)
    split=fold['split'];info=json.loads((root/'prepare/source.json').read_text());validate_split(info,split)
    fitted=fit_model(plan,root,folder,'numerical',split['train'],split['validation'],device,
        {'prediction_indices':fold['prediction_indices'],'OOF_role':fold['role'],
         'selection_indices':split['validation'],'selection_and_fit_only_before_predictions':True})
    model=NumericalPredictor.load(folder/'model.pt',device);x,_=read_inputs(root,'numerical')
    if model.metadata['train_indices']!=split['train'] or model.metadata['validation_indices']!=split['validation']:
        raise ValueError('First-stage fitting/selection provenance mismatch')
    ids=fold['prediction_indices'];overlays=[];rain=[];valid=[];started=time.perf_counter()
    for lo in range(0,len(ids),8):
        output=model.predict(x[ids[lo:lo+8]])
        overlays.append(output['overlay_interleaved'].cpu());rain.append(output['rain_mm'].cpu());valid.append(output['valid'].cpu())
    if device=='cuda': torch.cuda.synchronize()
    inference_seconds=time.perf_counter()-started
    np.savez_compressed(folder/'predictions.npz',indices=np.asarray(ids),issuance_times_utc=np.asarray(info['times'])[ids],
        overlay_interleaved=torch.cat(overlays).numpy(),rain_mm=torch.cat(rain).numpy(),valid=torch.cat(valid).numpy(),
        horizons_hours=np.array([1,3]),source_sha256=np.asarray(info['sha256']),checkpoint_sha256=np.asarray(fitted['checkpoint_sha256']))
    write_json(folder/'provenance.json',{'manifest_id':plan['manifest_id'],**fold,
        'checkpoint_sha256':fitted['checkpoint_sha256'],'normalization_fit_indices':split['train'],
        'selection_indices':split['validation'],'inference_seconds':inference_seconds,
        'validity_rule':output['validity_rule'],'validity_rule_validated':False})
    receipt(folder,plan,[folder/p for p in ['model.pt','fit_complete.json','predictions.npz','provenance.json']],**fitted)


def run_model(plan,root,kind,device):
    folder=root/kind;folder.mkdir(parents=True,exist_ok=True)
    if kind=='overlay':
        if not all(completed(root/f'fold-{i}',plan) for i in range(4)): raise ValueError('OOF prerequisites missing')
    result=fit_model(plan,root,folder,kind,plan['design']['second_stage_train'],
        plan['design']['outer_split']['validation'],device,{'outer_test_not_used_for_selection':True,
          'second_stage_training_cohort_matched':True,'OOF_manifest_id':plan['manifest_id'] if kind=='overlay' else None})
    receipt(folder,plan,[folder/p for p in ['model.pt','fit_complete.json','history.jsonl','validation-reference.npz']],**result)


def main(default_stage=None):
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--manifest',default='experiments/comparison_manifest.json')
    parser.add_argument('--root');parser.add_argument('--stage',default=default_stage,
        choices=['prepare','fold','satellite','direct','overlay','summary'])
    parser.add_argument('--index',type=int,default=0);parser.add_argument('--device',default='cuda')
    parser.add_argument('--data',default='data/processed/supervised.npz')
    parser.add_argument('--reference-dir',help='Runtime numerical-reference directory; frozen provenance is unchanged')
    parser.add_argument('--reference-kind',choices=['historical','new'],default='historical')
    args=parser.parse_args();torch.set_num_threads(4);configure_precision()
    if default_stage and args.stage!=default_stage: parser.error('Entry point contract cannot be overridden')
    plan=json.loads(Path(args.manifest).read_text())
    if plan_id(plan)!=plan['manifest_id']: raise ValueError('Design changed after freeze')
    root=Path(args.root or plan['remote_root']);stage=f'fold-{args.index}' if args.stage=='fold' else args.stage
    if stage is None: parser.error('--stage required')
    folder=root/stage;folder.mkdir(parents=True,exist_ok=True)
    if completed(folder,plan,verify_hash=True): print('Reusing verified completed stage',stage);return
    write_json(folder/'status.json',{'status':'running','manifest_id':plan['manifest_id'],'job_id':os.environ.get('SLURM_JOB_ID')})
    try:
        if args.stage=='prepare': prepare(plan,root,args.data)
        elif args.stage=='fold': run_fold(plan,root,args.index,args.device)
        elif args.stage=='summary':
            from comparison_results import summarize
            summarize(plan,root,args.device,args.reference_dir,args.reference_kind)
        else: run_model(plan,root,args.stage,args.device)
    except Exception as error:
        write_json(folder/'status.json',{'status':'failed','reason':str(error),'traceback':traceback.format_exc()})
        raise


if __name__=='__main__': main()
