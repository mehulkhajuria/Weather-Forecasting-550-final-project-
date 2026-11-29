"""Train the existing 30-input/4-output FNO; save fitted preprocessing with it."""
import argparse
import json
import platform
import os
import time
from pathlib import Path
import numpy as np
import torch
from neuralop.models import FNO
from neuralop.training import AdamW
from torch.utils.data import DataLoader, TensorDataset
from numerical_runtime import (InterleavedNormalizer, NumericalPredictor, calc_error,
                               load_data, physical_metrics, save_predictor, configure_precision)


def main():
    p=argparse.ArgumentParser(__doc__)
    for name in ['train_left','train_right','validation_left','validation_right']:
        p.add_argument(name,type=int)
    p.add_argument('checkpoint',help='Bundle path, e.g. data/runs/numerical/model.pt')
    p.add_argument('epochs',type=int)
    p.add_argument('--data',default='data/processed/supervised.npz')
    p.add_argument('--split-file',help='Reviewed chronological split JSON; overrides index ranges')
    p.add_argument('--diagnostic-overlap',action='store_true',help='One-sample memorization only')
    p.add_argument('--device',default='cpu')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--seed',type=int,default=550)
    args=p.parse_args()
    if min(args.epochs,args.batch_size,args.threads)<1: p.error('Epochs, batch size and threads must be positive')
    configure_precision()
    torch.set_num_threads(args.threads); torch.manual_seed(args.seed); np.random.seed(args.seed)
    x,y,info=load_data(args.data)
    split=None
    if args.split_file:
        from numerical_splits import validate_split
        split=json.loads(Path(args.split_file).read_text()); validate_split(info,split)
        if args.diagnostic_overlap: raise ValueError('A study split cannot use diagnostic overlap')
        train_idx,val_idx=split['train'],split['validation']
    else:
        a,b,c,d=args.train_left,args.train_right,args.validation_left,args.validation_right
        if not (0<=a<b<=len(x) and 0<=c<d<=len(x)): raise ValueError('Invalid sample bounds')
        train_idx,val_idx=list(range(a,b)),list(range(c,d))
        if not args.diagnostic_overlap:
            raise ValueError('Production training requires --split-file; overlap is diagnostic only')
        if train_idx!=val_idx or len(train_idx)!=1:
            raise ValueError('Diagnostic overlap requires one identical training/validation sample')
    tx,ty=x[train_idx].to(args.device),y[train_idx].to(args.device)
    vx,vy=x[val_idx].to(args.device),y[val_idx].to(args.device)
    in_norm=InterleavedNormalizer.fit(tx.cpu()).to(args.device)
    out_norm=InterleavedNormalizer.fit(ty.cpu()).to(args.device)
    config={'n_modes':(12,12),'in_channels':30,'out_channels':4,'hidden_channels':32,'positional_embedding':'grid'}
    model=FNO(**config).to(args.device)
    predictor=NumericalPredictor(model,in_norm,out_norm,{})
    optimizer=AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=args.lr*.01)
    loader=DataLoader(TensorDataset(tx,ty),batch_size=args.batch_size,shuffle=True,
                      generator=torch.Generator().manual_seed(args.seed))
    output=Path(args.checkpoint); output.parent.mkdir(parents=True,exist_ok=True)

    @torch.no_grad()
    def evaluate(ex,ey):
        model.eval(); total=0.; count=0; predictions=[]
        for lo in range(0,len(ex),args.batch_size):
            xx,yy=ex[lo:lo+args.batch_size],ey[lo:lo+args.batch_size]
            pred=predictor.predict(xx); cells=int((yy[:,1::2]>.5).sum())
            total+=calc_error(y=out_norm.transform(yy),y_pred=pred['normalized_interleaved']).item()*cells
            count+=cells; predictions.append(pred['physical_interleaved'].cpu())
        physical=torch.cat(predictions)
        return total/count,physical_metrics(ey.cpu(),physical),physical

    initial,initial_physical,_=evaluate(tx,ty)
    best=float('inf'); first_gradient=None; first_update=None; started=time.perf_counter()
    metadata={'dataset':info,'train_indices':train_idx,'validation_indices':val_idx,'split':split,
              'diagnostic_only':args.diagnostic_overlap,'arguments':vars(args),
              'optimizer':{'class':'neuralop.training.AdamW','lr':args.lr,'weight_decay':1e-4,
                           'betas':[.9,.999],'eps':1e-6},
              'scheduler':{'class':'CosineAnnealingLR','T_max':args.epochs,'eta_min':args.lr*.01},
              'hardware':{'platform':platform.platform(),'device':args.device,'cuda':torch.version.cuda,
                          'threads':torch.get_num_threads(),
                          'slurm':{k:os.environ.get(k) for k in ['SLURM_JOB_ID','SLURM_JOB_PARTITION',
                              'SLURM_JOB_NODELIST','SLURM_CPUS_PER_TASK','SLURM_JOB_GPUS']},
                          'gpu':torch.cuda.get_device_name() if args.device.startswith('cuda') else None},
              'normalization':'training-only shared statistics; binary masks untouched; missing inputs zero',
              'output_units':'mm; [+1h value, mask, +3h value, mask]',
              'predicted_mask_channels':'unsupervised; not validity estimates'}
    with output.with_suffix('.epochs.jsonl').open('w') as log:
        for epoch in range(args.epochs):
            model.train(); total=0.; count=0
            for bx,by in loader:
                optimizer.zero_grad(set_to_none=True)
                pred=model(in_norm.transform(bx)); loss=calc_error(y=out_norm.transform(by),y_pred=pred)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                if first_gradient is None:
                    grads=[q.grad for q in model.parameters() if q.grad is not None]
                    if not all(torch.isfinite(g).all() for g in grads): raise FloatingPointError('Nonfinite gradients')
                    first_gradient=float(torch.sqrt(sum(g.abs().square().sum() for g in grads)))
                    before=[q.detach().clone() for q in model.parameters()]
                optimizer.step()
                if first_update is None:
                    first_update=float(torch.sqrt(sum((q.detach()-old).abs().square().sum()
                                                     for q,old in zip(model.parameters(),before))))
                    if min(first_gradient,first_update)<=0: raise RuntimeError('No learning update')
                    del before
                cells=int((by[:,1::2]>.5).sum()); total+=loss.item()*cells; count+=cells
            rate=optimizer.param_groups[0]['lr']; scheduler.step()
            val_loss,val_physical,val_prediction=evaluate(vx,vy)
            row={'epoch':epoch+1,'train_normalized_mse_preupdate':total/count,
                 'validation_normalized_mse':val_loss,'validation_physical':val_physical,
                 'learning_rate':rate,'elapsed_seconds':time.perf_counter()-started}
            log.write(json.dumps(row)+'\n'); log.flush()
            if val_loss<best:
                best=val_loss; metadata.update({'selected_epoch':epoch+1,
                    'selection_metric':'validation_normalized_mse','selected_validation_loss':val_loss})
                save_predictor(output,model,in_norm,out_norm,config,metadata,optimizer,scheduler)
                # Persist predictions made BEFORE saving/loading the checkpoint.
                np.savez_compressed(output.with_suffix('.reference.npz'),indices=np.asarray(val_idx),
                    predictions_mm=val_prediction[:,0::2].numpy(),targets_mm=vy[:,0::2].cpu().numpy())
            if epoch==0 or (epoch+1)%25==0 or epoch+1==args.epochs: print(json.dumps(row),flush=True)
    selected=NumericalPredictor.load(output,args.device); predictor=selected; model=selected.model
    final_train,physical_train,_=evaluate(tx,ty); final_val,physical_val,val_pred=evaluate(vx,vy)
    with np.load(output.with_suffix('.reference.npz'),allow_pickle=False) as reference:
        reload_delta=float(np.max(np.abs(val_pred[:,0::2].numpy()-reference['predictions_mm'])))
        np.testing.assert_allclose(val_pred[:,0::2].numpy(),reference['predictions_mm'],rtol=1e-5,atol=1e-5)
    ranges=lambda a:[float(a.min()),float(a.max())]
    support=ty[:,1::2]>.5; rainfall=ty[:,0::2][support]
    report={'diagnostic_only':args.diagnostic_overlap,'dataset_sha256':info['sha256'],
            'sample_indices':train_idx,'issuance_times_utc':[info['times'][i] for i in train_idx],
            'input_shape':list(tx.shape),'output_shape':list(ty.shape),
            'rainfall':{'min_mm':float(rainfall.min()),'max_mm':float(rainfall.max()),
                        'mean_mm':float(rainfall.mean()),'positive_fraction':float((rainfall>0).float().mean())},
            'valid_input_cells':int((tx[:,1::2]>.5).sum()),'valid_target_cells':int(support.sum()),
            'input_physical_range':ranges(tx[:,0::2]),'input_normalized_range':ranges(in_norm.transform(tx)[:,0::2]),
            'target_normalized_range':ranges(out_norm.transform(ty)[:,0::2]),
            'initial_train_normalized_mse':initial,'initial_physical':initial_physical,
            'final_train_normalized_mse':final_train,'final_validation_normalized_mse':final_val,
            'physical_train':physical_train,'physical_validation':physical_val,
            'first_gradient_norm':first_gradient,'first_parameter_update_norm':first_update,
            'epochs_completed':args.epochs,'selected_epoch':selected.metadata['selected_epoch'],
            'elapsed_seconds':time.perf_counter()-started,'checkpoint':str(output),'hardware':metadata['hardware']}
    report['training_to_checkpoint_max_absolute_difference_mm']=reload_delta
    output.with_suffix('.report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
