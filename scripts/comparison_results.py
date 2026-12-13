"""Matched physical evaluation, episode metrics and evidence-derived paper assets."""
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from numerical_runtime import NumericalPredictor,interleave,physical_metrics
from numerical_splits import validate_split
from comparison_experiments import completed,write_json,receipt,read_inputs,predict,file_sha


def scores(y,rain,groups):
    prediction=interleave(torch.from_numpy(rain),torch.ones_like(y[:,1::2]))
    rainy=((y[:,0::2]>0)&(y[:,1::2]>.5)).flatten(1).any(1)
    result={'physical':physical_metrics(y,prediction),'subsets':{},'rainfall_episodes':{}}
    for name,selected in [('rainy',rainy),('dry',~rainy)]:
        result['subsets'][name]={'samples':int(selected.sum()),'metrics':physical_metrics(y[selected],prediction[selected]) if selected.any() else None}
    for group in dict.fromkeys(groups):
        if not group.startswith('rain_'): continue
        selected=torch.as_tensor(np.asarray(groups)==group)
        result['rainfall_episodes'][group]={'samples':int(selected.sum()),'metrics':physical_metrics(y[selected],prediction[selected])}
    return result


def reference_directory(plan,override=None,kind='historical'):
    if kind not in ['historical','new']:
        raise ValueError('Reference kind must be historical or new')
    folder=Path(override or plan['design']['reference']['remote_directory']).expanduser().resolve()
    required=['model.pt','model.report.json','model.epochs.jsonl','test-predictions.npz']
    missing=[name for name in required if not (folder/name).is_file()]
    if missing:
        raise FileNotFoundError(f'Numerical reference unavailable at {folder}: {missing}. Supply --reference-dir; a new reference must be requested explicitly.')
    if kind=='historical' and file_sha(folder/'model.pt')!=plan['design']['reference']['checkpoint_sha256']:
        raise ValueError('Historical numerical checkpoint checksum differs from the frozen manifest')
    metadata=NumericalPredictor.load(folder/'model.pt').metadata
    if metadata['dataset']['sha256']!=plan['design']['dataset_sha256'] or metadata.get('split')!=plan['design']['outer_split']:
        raise ValueError('Numerical reference dataset or split differs from the frozen comparison')
    return folder


def summarize(plan,root,device,reference_dir=None,reference_kind='historical'):
    ref=reference_directory(plan,reference_dir,reference_kind)
    folder=root/'summary';folder.mkdir(parents=True,exist_ok=True)
    for stage in ['prepare']+[f'fold-{i}' for i in range(4)]+['satellite','direct','overlay']:
        if not completed(root/stage,plan): raise ValueError(f'Prerequisite not completed: {stage}')
    info=json.loads((root/'prepare/source.json').read_text());outer=plan['design']['outer_split'];ids=outer['test']
    with np.load(root/'prepare/inputs.npz',allow_pickle=False) as data:
        all_y=torch.from_numpy(data['y']);y=all_y[ids];lat,lon=data['lat_grid'],data['lon_grid']
    oof_checks=[]
    for i,fold in enumerate(plan['design']['folds']):
        source=root/f'fold-{i}';provenance=json.loads((source/'provenance.json').read_text())
        validate_split(info,fold['split'])
        model=NumericalPredictor.load(source/'model.pt',device='cpu')
        if model.metadata['train_indices']!=fold['split']['train'] or model.metadata['validation_indices']!=fold['split']['validation']:
            raise ValueError('Saved first-stage model used unexpected fitting/selection rows')
        fitted=json.loads((source/'fit_complete.json').read_text())
        if provenance['normalization_fit_indices']!=fold['split']['train'] or provenance['checkpoint_sha256']!=fitted['checkpoint_sha256']:
            raise ValueError('OOF normalizer/checkpoint provenance differs')
        with np.load(source/'predictions.npz',allow_pickle=False) as data:
            if data['indices'].tolist()!=fold['prediction_indices']: raise ValueError('OOF index mismatch')
            if data['issuance_times_utc'].tolist()!=[info['times'][j] for j in fold['prediction_indices']]: raise ValueError('OOF time mismatch')
            if str(data['checkpoint_sha256'])!=fitted['checkpoint_sha256']: raise ValueError('OOF checkpoint mismatch')
        oof_checks.append({'fold':i,'fit':len(fold['split']['train']),'selection':len(fold['split']['validation']),
                           'predicted':len(fold['prediction_indices']),'selection_is_past':True,
                           'normalization_fit_indices_match':True,'checkpoint_sha256':provenance['checkpoint_sha256']})
    write_json(folder/'oof-verification.json',{'manifest_id':plan['manifest_id'],'folds':oof_checks,
        'warmup_no_overlay':plan['design']['warmup_or_oof_boundary_excluded'],
        'matched_second_stage_train':plan['design']['second_stage_train'],
        'label_availability_limitation':plan['design']['label_availability']})
    forecasts={};results={};configs={};groups=[info['episodes'][i] for i in ids]
    with np.load(ref/'test-predictions.npz',allow_pickle=False) as data:
        if data['indices'].tolist()!=ids: raise ValueError('Numerical reference test cohort differs')
        np.testing.assert_array_equal(data['targets_mm'],y[:,0::2].numpy())
        np.testing.assert_array_equal(data['target_valid'],y[:,1::2].numpy()>.5)
        np.testing.assert_array_equal(data['issuance_times_utc'],np.asarray(info['times'])[ids])
        forecasts['numerical']=data['predictions_mm']
    results['numerical']=scores(y,forecasts['numerical'],groups)
    results['numerical']['costs']={'inference_seconds':None,'note':'Reused completed predictions; original inference timing not recorded.'}
    ref_report=json.loads((ref/'model.report.json').read_text())
    results['numerical']['training_seconds']=ref_report['elapsed_seconds'];results['numerical']['selected_epoch']=ref_report['selected_epoch']
    history=[json.loads(row) for row in (ref/'model.epochs.jsonl').read_text().splitlines()]
    selected=next(row for row in history if row['epoch']==ref_report['selected_epoch'])
    development={'selected_epoch':selected['epoch'],
        'first_train_normalized_mse':history[0]['train_normalized_mse_preupdate'],
        'last_train_normalized_mse':history[-1]['train_normalized_mse_preupdate'],
        'selected_validation_normalized_mse':selected['validation_normalized_mse'],
        'last_validation_normalized_mse':history[-1]['validation_normalized_mse'],
        'selected_validation_events':selected['validation_physical']['all']['event_thresholds_mm_per_hour'],
        'interpretation':'Later fitting reduces training error while validation error rises. The selected validation forecast has no >=1 mm hits. This supports retaining the early checkpoint and investigating sparse rain and distribution shift, not selecting another checkpoint on test scores.'}
    for name in ['train','validation']:
        a=all_y[outer[name]][:,0::2];mask=all_y[outer[name]][:,1::2]>.5;values=a[mask]
        development[name]={'samples':len(a),'mean_mm':float(values.mean()),'max_mm':float(values.max()),
            'positive_pixel_fraction':float((values>0).float().mean()),
            'at_least_1mm_pixel_fraction':float((values>=1).float().mean()),
            'at_least_5mm_pixel_fraction':float((values>=5).float().mean())}
    write_json(folder/'numerical-development-review.json',development)
    for kind in ['satellite','direct','overlay']:
        model=NumericalPredictor.load(root/kind/'model.pt',device);x,_=read_inputs(root,kind,plan)
        started=time.perf_counter()
        forecasts[kind]=predict(model,x[ids],plan['design']['input_channels'][kind])
        if device=='cuda': torch.cuda.synchronize()
        seconds=time.perf_counter()-started
        result=scores(y,forecasts[kind],groups)
        fitted=json.loads((root/kind/'fit_complete.json').read_text())
        result.update(selected_epoch=fitted['selected_epoch'],training_seconds=fitted['training_seconds'],
            costs={'second_stage_inference_seconds':seconds,'seconds_per_sample':seconds/len(ids)})
        if kind=='overlay':
            result['costs']['first_stage_predictions_cached']=True
            result['costs']['first_stage_final_cost']=json.loads((root/'fold-3/provenance.json').read_text())['inference_seconds']
        results[kind]=result
        configs[kind]={'model':model.metadata['model_configuration'],'training':model.metadata['configuration'],
                       'train_indices':model.metadata['train_indices'],'selected_epoch':fitted['selected_epoch']}
        np.savez_compressed(folder/f'{kind}-test-predictions.npz',indices=ids,issuance_times_utc=np.asarray(info['times'])[ids],
                            predictions_mm=forecasts[kind],targets_mm=y[:,0::2].numpy(),target_valid=y[:,1::2].numpy()>.5)
    training=all_y[plan['design']['second_stage_train']];mask=training[:,1::2]>.5
    climatology=(training[:,0::2]*mask).sum(0)/mask.sum(0).clamp(min=1)
    for name,forecast in [('zero',np.zeros_like(forecasts['numerical'])),
                          ('climatology',climatology.unsqueeze(0).expand(len(ids),-1,-1,-1).numpy())]:
        results[name]=scores(y,forecast,groups)
    summary={'manifest_id':plan['manifest_id'],'status':'completed_verified','provisional':True,
        'test_previously_seen':True,'prior_numerical_job':'64567986' if reference_kind=='historical' else None,
        'reference_kind':reference_kind,'reference_directory':str(ref),'test_samples':len(ids),
        'train_samples_matched':len(plan['design']['second_stage_train']),'validation_samples':len(outer['validation']),
        'models':results,'configurations':configs,'persistence':plan['design']['persistence'],
        'limitations':['Original five-feature source dataset; Veda final schema unverified.',
          'Only two held-out rainfall-episode groups; not statistically independent storms.',
          'Numerical reference already evaluated this test interval before the comparison plan.',
          'Prediction masks encode input support, not calibrated forecast validity.',
          '24h label-availability embargo is a retrospective assumption.',
          'Numerical reference trained on 1405 rows; three satellite variants share the smaller OOF-eligible cohort.']}
    write_json(folder/'results.json',summary)
    with (folder/'performance.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['model','horizon','MSE_mm2','RMSE_mm','MAE_mm','CSI_0.1','CSI_1','CSI_5','precision_1','recall_1','false_alarms_1','misses_5'])
        for name,result in results.items():
            for horizon in ['+1h','+3h']:
                m=result['physical'][horizon];e=m['event_thresholds_mm_per_hour']
                writer.writerow([name,horizon,m['mse_mm2'],m['rmse_mm'],m['mae_mm'],*[e[t]['csi'] for t in ['0.1','1.0','5.0']],e['1.0']['precision'],e['1.0']['recall'],e['1.0']['false_alarms'],e['5.0']['misses']])
    tex=['% Measured provisional results; same previously evaluated test interval.',r'\begin{tabular}{llrrr}',r'Model & Horizon & MSE (mm$^2$) & RMSE (mm) & MAE (mm) \\',r'\hline']
    for name,result in results.items():
        for h in ['+1h','+3h']:
            m=result['physical'][h];tex.append(f"{name} & {h} & {m['mse_mm2']:.4f} & {m['rmse_mm']:.4f} & {m['mae_mm']:.4f} "+r'\\')
    tex.append(r'\end{tabular}');(folder/'performance.tex').write_text('\n'.join(tex)+'\n')
    make_figures(folder,forecasts,y,ids,info,lat,lon)
    direct=results['direct']['physical'];overlay=results['overlay']['physical']
    text=['Measured direct fusion versus learned overlay (provisional).']
    for h in ['+1h','+3h']:
        text.append(f"{h}: direct MSE {direct[h]['mse_mm2']:.6f}; overlay MSE {overlay[h]['mse_mm2']:.6f}. MAE {direct[h]['mae_mm']:.6f} versus {overlay[h]['mae_mm']:.6f} mm.")
    text+=['Update paper Results with performance.tex and performance.csv; add rainy/dry and episode metrics from results.json.',
           'Update architecture text with model_configurations in results.json: 6/36/10 interleaved input channels and four output channels, of which two are physical rainfall maps.',
           'Use oof-verification.json for forward-chaining provenance; use forecast-rainy/dry figures for the presentation Results and Analysis slides.',
           'State prior test exposure and dataset/episode/latency limitations. No independent confirmation or broad generalization claim is supported.']
    (folder/'paper_presentation_updates.txt').write_text('\n'.join(text)+'\n')
    files=[p for p in folder.iterdir() if p.is_file() and p.name not in ['completion.json','status.json']]
    receipt(folder,plan,files,test_samples=len(ids),models=list(results),oof_verified=True)
    write_json(root/'completion_manifest.json',{'manifest_id':plan['manifest_id'],
        'stages':{k:json.loads((root/k/'completion.json').read_text()) for k in plan['stages']},
        'status':'completed_verified','result_summary':str(folder/'results.json')})


def make_figures(folder,forecasts,y,ids,info,lat,lon):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    truth=y[:,0::2].numpy();wet=int(np.argmax(truth[:,0].mean((1,2))))
    dry_ids=np.flatnonzero(~(truth>0).any((1,2,3)));cases={'rainy':wet}
    if len(dry_ids): cases['dry']=int(dry_ids[0])
    for case,row in cases.items():
        arrays={'Observed':truth[row],**{k:v[row] for k,v in forecasts.items()}}
        low=min(0.,min(float(v.min()) for v in arrays.values()));high=max(float(v.max()) for v in arrays.values())
        figure,axes=plt.subplots(2,5,figsize=(19,7),layout='constrained')
        for col,(name,values) in enumerate(arrays.items()):
            for h in range(2):
                image=axes[h,col].pcolormesh(lon,lat,values[h],shading='auto',cmap='viridis',vmin=low,vmax=max(high,.1))
                axes[h,col].set_title(f'{name}: +{[1,3][h]}h',fontsize=12)
                axes[h,col].set_xlabel('Longitude');
                if col==0: axes[h,col].set_ylabel('Latitude')
        figure.colorbar(image,ax=axes.ravel().tolist(),label='One-hour rainfall (mm)')
        figure.suptitle(f'Provisional matched held-out forecasts | {info["times"][ids[row]]}')
        figure.savefig(folder/f'forecast-{case}.png',dpi=180);figure.savefig(folder/f'forecast-{case}.pdf');plt.close(figure)
