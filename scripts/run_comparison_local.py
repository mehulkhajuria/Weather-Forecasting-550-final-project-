"""Run the existing comparison stages locally, or a bounded reproducibility check."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from comparison_experiments import (prepare,completed,fit_model,run_fold,run_model,
    read_inputs,predict,write_json,file_sha)
from comparison_plan import plan_id
from comparison_results import reference_directory,scores,summarize
from numerical_runtime import NumericalPredictor
from numerical_splits import validate_split

ROOT=Path(__file__).resolve().parents[1]
KINDS=['satellite','direct','overlay']


def check_output(output,plan,reference=None):
    output=Path(output).resolve()
    protected=[ROOT/plan['local_root']]
    if reference: protected.append(Path(reference).resolve())
    for path in protected:
        path=path.resolve()
        if output==path or output.is_relative_to(path) or path.is_relative_to(output):
            raise ValueError(f'Output overlaps historical/reference artifacts: {path}')
    if 'comparison-v1' in output.parts or 'job-64567986' in output.parts:
        raise ValueError('Use a new output directory, not a historical run directory')
    return output


def rows(ids,y,count):
    """Small deterministic subset, including a rainy example when available."""
    rain=y[ids,0::2].mean((1,2,3)).numpy()
    candidates=[ids[int(np.argmax(rain))],ids[0],ids[-1],*ids]
    return sorted(list(dict.fromkeys(candidates))[:count])


def smoke_plan(frozen,y):
    plan=copy.deepcopy(frozen)
    design=plan['design'];outer=design['outer_split']
    outer['validation']=rows(outer['validation'],y,2);outer['test']=rows(outer['test'],y,2)
    design['configuration']['epochs']=1;design['configuration']['batch_size']=2
    eligible=[]
    for index,fold in enumerate(design['folds']):
        split=fold['split']
        split['train']=rows(split['train'],y,4);split['validation']=rows(split['validation'],y,2)
        predictions=rows(fold['prediction_indices'],y,2) if index<3 else sorted(outer['validation']+outer['test'])
        fold['prediction_indices']=predictions;split['test']=predictions
        fold['role']='smoke: causal plumbing check only'
        validate_split(design['source'],split)
        if index<3: eligible+=predictions
    design['second_stage_train']=sorted(eligible)
    design['reference']={'job_id':None,'label':'new smoke checkpoint; not historical numerical reference'}
    design['run_kind']='smoke';plan['manifest_id']=plan_id(plan)
    plan['stages']={stage:{'completion_receipt':stage+'/completion.json'} for stage in frozen['stages']}
    return plan


def numerical_reference(plan,root,data,device):
    """Explicit new reference training, separate from historical job 64567986."""
    folder=root/'numerical_reference';folder.mkdir(exist_ok=True)
    config=plan['design']['configuration'];split=plan['design']['outer_split']
    write_json(folder/'splits.json',split)
    if not (folder/'model.report.json').exists():
        command=[sys.executable,str(ROOT/'scripts/train_numerical_fnn_with_validity.py'),
            '0','1','0','1',str(folder/'model.pt'),str(config['epochs']),'--data',str(data),
            '--split-file',str(folder/'splits.json'),'--device',device,'--batch-size',str(config['batch_size']),
            '--lr',str(config['lr']),'--seed',str(config['seed'])]
        subprocess.run(command,check=True)
    if not (folder/'test-predictions.npz').exists():
        subprocess.run([sys.executable,str(ROOT/'scripts/test_inference.py'),'0',str(folder/'model.pt'),
            '--data',str(data),'--split-file',str(folder/'splits.json'),'--device',device,
            '--output',str(folder/'evaluation.json'),'--save-predictions',str(folder/'test-predictions.npz')],check=True)
    reference_directory(plan,folder,'new')
    write_json(folder/'run_identity.json',{'kind':'new reference run','historical_job_id':None,
        'checkpoint_sha256':file_sha(folder/'model.pt'),'manifest_id':plan['manifest_id']})
    return folder


def run(args):
    torch.set_num_threads(4)
    frozen=json.loads(args.manifest.read_text(encoding='utf-8'))
    if plan_id(frozen)!=frozen['manifest_id']: raise ValueError('Frozen comparison design checksum differs')
    data=args.data.expanduser().resolve()
    if not data.is_file(): raise FileNotFoundError(f'Dataset not found: {data}')
    if args.device=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA requested but unavailable')
    reference=None
    if args.reference_dir or (not args.smoke and not args.train_reference):
        path=args.reference_dir or ROOT/frozen['design']['reference']['local_directory']
        reference=reference_directory(frozen,path)
    output=check_output(args.output,frozen,reference)
    identity_path=output/'local_run.json'
    source_paths=[Path(__file__),*[(ROOT/'scripts')/name for name in ['comparison_experiments.py','comparison_results.py','numerical_runtime.py','numerical_splits.py','comparison_plan.py','inspect_processed_data.py']]]
    signature={'frozen_manifest_sha256':file_sha(args.manifest),'smoke':args.smoke,'device':args.device,
        'reference_directory':str(reference) if reference else None,'train_reference':args.train_reference,
        'code_sha256':hashlib.sha256(b''.join(p.read_bytes() for p in source_paths)).hexdigest()}
    if output.exists() and any(output.iterdir()):
        if not args.resume: raise ValueError('Output is nonempty; use --resume or a new directory')
        if not identity_path.exists() or json.loads(identity_path.read_text())['signature']!=signature:
            raise ValueError('Resume configuration/source differs from the existing run')
    output.mkdir(parents=True,exist_ok=True)
    data_stat={'bytes':data.stat().st_size,'mtime_ns':data.stat().st_mtime_ns,'path':str(data)}
    if identity_path.exists():
        prior=json.loads(identity_path.read_text())
        if prior['data']!=data_stat and file_sha(data)!=frozen['design']['dataset_sha256']:
            raise ValueError('Resume dataset differs from the frozen source')
    else:
        write_json(identity_path,{'kind':'smoke' if args.smoke else 'new comparison run',
            'signature':signature,'data':data_stat,'historical_run_modified':False})
    if not completed(output/'prepare',frozen,verify_hash=True):
        print('Loading and validating dataset',flush=True)
        prepare(frozen,output,data)
    _,y=read_inputs(output,'numerical')
    plan=smoke_plan(frozen,y) if args.smoke else copy.deepcopy(frozen)
    plan['stages']={stage:{'completion_receipt':stage+'/completion.json'} for stage in frozen['stages']}
    plan['execution_root']=str(output)
    plan['source_manifest_id']=frozen['manifest_id']
    write_json(output/'local_plan.json',plan)
    if args.smoke:
        print('Checking numerical model',flush=True)
        folder=output/'numerical_reference';folder.mkdir(exist_ok=True)
        fitted=fit_model(plan,output,folder,'numerical',rows(plan['design']['outer_split']['train'],y,4),
            plan['design']['outer_split']['validation'],args.device,{'run_kind':'smoke','historical_job_id':None})
        reference=folder
    elif args.train_reference:
        reference=numerical_reference(plan,output,data,args.device)
    for index in range(4):
        if not completed(output/f'fold-{index}',plan,verify_hash=True):
            print(f'Checking causal fold {index}' if args.smoke else f'Running causal fold {index}',flush=True)
            run_fold(plan,output,index,args.device)
    for kind in KINDS:
        if not completed(output/kind,plan,verify_hash=True):
            print(('Checking ' if args.smoke else 'Training ')+kind+' model',flush=True)
            run_model(plan,output,kind,args.device)
    if args.smoke:
        checks={}
        for kind in ['numerical',*KINDS]:
            folder=reference if kind=='numerical' else output/kind
            model=NumericalPredictor.load(folder/'model.pt',args.device)
            x,y=read_inputs(output,kind,plan);ids=plan['design']['outer_split']['test']
            channels=30 if kind=='numerical' else plan['design']['input_channels'][kind]
            forecast=predict(model,x[ids],channels)
            evaluated=scores(y[ids],forecast,[plan['design']['source']['episodes'][i] for i in ids])
            assert all(np.isfinite(evaluated['physical'][h]['mse_mm2']) for h in ['+1h','+3h'])
            fit=json.loads((folder/'fit_complete.json').read_text())
            assert fit['gradient_norm']>0 and fit['parameter_update_norm']>0
            np.savez_compressed(output/f'smoke_{kind}_predictions.npz',indices=ids,
                issuance_times_utc=np.asarray(plan['design']['source']['times'])[ids],forecast_horizons_hours=[1,3],
                predictions_mm=forecast,targets_mm=y[ids,0::2].numpy(),target_valid=y[ids,1::2].numpy()>.5,
                run_kind='smoke; not scientific results')
            checks[kind]={'input_channels':channels,'physical_shape':list(forecast.shape),
                'optimizer_update':True,'checkpoint_reload':True,'evaluation_invoked':True}
        write_json(output/'smoke_report.json',{'kind':'smoke; not scientific results','status':'passed',
            'source_dataset_sha256':frozen['design']['dataset_sha256'],'models':checks,
            'oof_folds':4,'historical_manifest_unchanged':file_sha(args.manifest)==signature['frozen_manifest_sha256']})
        print('Checkpoint reload and inference passed\nSmoke test passed',flush=True)
    elif not completed(output/'summary',plan,verify_hash=True):
        summarize(plan,output,args.device,reference,'new' if args.train_reference else 'historical')


def main(argv=None):
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--data',type=Path,default=Path(os.environ.get('WEATHER550_NPZ',ROOT/'data/processed/supervised.npz')))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,default=ROOT/'experiments/comparison_manifest.json')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--reference-dir',type=Path)
    parser.add_argument('--train-reference',action='store_true',help='Explicitly fit a NEW reference in a full run')
    parser.add_argument('--resume',action='store_true')
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--smoke',action='store_true',help='One epoch per model/fold; no final result tables')
    modes.add_argument('--full',action='store_true',help='Run the complete frozen training budget in a new directory')
    args=parser.parse_args(argv)
    if args.reference_dir and args.train_reference: parser.error('Choose --reference-dir or --train-reference')
    if args.smoke and args.train_reference: parser.error('--train-reference is for --full; smoke already creates a bounded reference')
    try: run(args)
    except (ValueError,FileNotFoundError) as error: parser.exit(1,str(error)+'\n')


if __name__=='__main__': main()
