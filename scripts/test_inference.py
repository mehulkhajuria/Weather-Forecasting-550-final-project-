"""Fresh-process inference using checkpoint-fitted normalization; errors in mm²/mm."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from numerical_runtime import NumericalPredictor, calc_error, load_data, physical_metrics


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('sample_index',type=int); p.add_argument('checkpoint')
    p.add_argument('--data',default='data/processed/supervised.npz')
    p.add_argument('--reference',help='Training-process .reference.npz for comparison')
    p.add_argument('--split-file',help='Evaluate untouched test partition instead of one sample')
    p.add_argument('--partition',choices=['validation','test'],default='test')
    p.add_argument('--device',default='cpu')
    p.add_argument('--save-predictions',help='Save actual predictions, targets, masks and timestamps')
    p.add_argument('--rtol',type=float,default=1e-5)
    p.add_argument('--atol',type=float,default=1e-5)
    p.add_argument('--output',help='Save JSON metrics')
    p.add_argument('--plot',help='Save observed/predicted rainfall maps for a single sample')
    args=p.parse_args(); torch.set_num_threads(4)
    x,y,info=load_data(args.data); predictor=NumericalPredictor.load(args.checkpoint,args.device)
    if info['sha256']!=predictor.metadata['dataset']['sha256']:
        raise ValueError('Checkpoint/dataset checksum mismatch; unreviewed replacement NPZ')
    indices=[args.sample_index]
    if args.split_file:
        from numerical_splits import validate_split
        split=json.loads(Path(args.split_file).read_text()); validate_split(info,split)
        if split!=predictor.metadata['split']: raise ValueError('Checkpoint/split mismatch')
        indices=split[args.partition]
    if not indices or min(indices)<0 or max(indices)>=len(x): raise ValueError('Invalid inference indices')
    outputs=[predictor.predict(x[indices[lo:lo+8]]) for lo in range(0,len(indices),8)]
    physical=torch.cat([o['physical_interleaved'].cpu() for o in outputs])
    normalized=torch.cat([o['normalized_interleaved'].cpu() for o in outputs])
    expected_output=y[indices]
    result={'indices':indices,'times':[info['times'][i] for i in indices],
            'normalized_mse':float(calc_error(y=predictor.out_norm.transform(expected_output.to(args.device)).cpu(),y_pred=normalized)),
            'physical':physical_metrics(expected_output,physical),
            'rain_output_shape':list(physical[:,0::2].shape),'output_units':'mm',
            'validity_rule':outputs[0]['validity_rule'],'validity_rule_validated':False}
    rainy=((expected_output[:,0::2]>0)&(expected_output[:,1::2]>.5)).flatten(1).any(1)
    result['rainy_dry']={}
    for label,selected in [('rainy',rainy),('dry',~rainy)]:
        result['rainy_dry'][label]={'samples':int(selected.sum()),'metrics':
            physical_metrics(expected_output[selected],physical[selected]) if selected.any() else None}
    if args.reference:
        with np.load(args.reference,allow_pickle=False) as reference:
            if reference['indices'].tolist()!=indices: raise ValueError('Reference indices differ')
            delta=float(np.max(np.abs(physical[:,0::2].numpy()-reference['predictions_mm'])))
            np.testing.assert_allclose(physical[:,0::2].numpy(),reference['predictions_mm'],rtol=args.rtol,atol=args.atol)
            result['reload_max_absolute_difference_mm']=delta
            result['reload_tolerance']={'rtol':args.rtol,'atol_mm':args.atol}
    if args.save_predictions:
        np.savez_compressed(args.save_predictions,indices=np.asarray(indices),
            issuance_times_utc=np.asarray(result['times']),forecast_horizons_hours=np.array([1,3]),
            predictions_mm=physical[:,0::2].numpy(),targets_mm=expected_output[:,0::2].numpy(),
            target_valid=expected_output[:,1::2].numpy()>.5,
            prediction_support_valid=torch.cat([o['valid'].cpu() for o in outputs]).numpy())
    if args.output: Path(args.output).write_text(json.dumps(result,indent=2))
    if args.plot:
        if len(indices)!=1: raise ValueError('Plotting requires one sample')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        with np.load(args.data,allow_pickle=False) as d:
            lat,lon=d['lat_grid'],d['lon_grid']
        observed=expected_output[0,0::2].numpy(); predicted=physical[0,0::2].numpy()
        valid=expected_output[0,1::2].numpy()>.5
        fig,axes=plt.subplots(2,2,figsize=(9,7),layout='constrained')
        low=min(0.,float(predicted.min())); high=max(float(observed.max()),float(predicted.max()))
        diagnostic=predictor.metadata.get('diagnostic_only',False)
        prediction_label='Memorized prediction' if diagnostic else 'Numerical forecast'
        for row,horizon in enumerate([1,3]):
            for col,(label,values) in enumerate([('Observed target',observed),(prediction_label,predicted)]):
                image=axes[row,col].pcolormesh(lon,lat,np.ma.array(values[row],mask=~valid[row]),
                    shading='auto',cmap='viridis',vmin=low,vmax=high)
                axes[row,col].set(title=f'{label}: +{horizon}h',xlabel='Longitude (degrees)',ylabel='Latitude (degrees)')
        fig.colorbar(image,ax=axes.ravel().tolist(),label='One-hour rainfall (mm)')
        if diagnostic: context='One-sample debugging only'
        elif indices[0] in predictor.metadata['split']['test']: context='Held-out provisional forecast'
        else: context='Provisional forecast outside held-out test'
        fig.suptitle(f'{context} | {info["times"][indices[0]]}')
        fig.savefig(args.plot,dpi=180); plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
