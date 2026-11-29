"""Freeze chronological comparison and first-stage prediction cohorts before fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from numerical_runtime import utc_seconds
from numerical_splits import validate_split


def plan_id(plan):
    return hashlib.sha256(json.dumps(plan['design'],sort_keys=True).encode()).hexdigest()


def first_stage_split(info, outer_train, predictions):
    times=utc_seconds(info['times']); groups=np.asarray(info['episodes'])
    first=times[min(predictions)]
    # Model fitting AND checkpoint selection must precede every prediction's inputs.
    pool=[i for i in outer_train if times[i]+np.timedelta64(27,'h') < first-np.timedelta64(210,'m')
          and groups[i] not in set(groups[predictions])]
    ordered=list(dict.fromkeys(groups[pool])); val_groups=[]; count=0
    for group in reversed(ordered):
        val_groups.append(group);count+=sum(groups[i]==group for i in pool)
        if count>=max(24,int(.2*len(pool))): break
    validation=[i for i in pool if groups[i] in val_groups]
    earliest=times[min(validation)]
    fit=[i for i in pool if groups[i] not in val_groups and
         times[i]+np.timedelta64(27,'h') < earliest-np.timedelta64(210,'m')]
    if len(fit)<64 or not validation: raise ValueError('Insufficient earlier fitting/selection history')
    split={'dataset_sha256':info['sha256'],'train':fit,'validation':validation,'test':predictions,
           'target_availability_embargo_hours':24}
    validate_split(info,split)
    assert max(times[fit+validation])+np.timedelta64(27,'h') < first-np.timedelta64(210,'m')
    return split


def make_plan(info, outer, reference):
    validate_split(info,outer)
    times=utc_seconds(info['times']);groups=np.asarray(info['episodes'])
    cuts=utc_seconds(['2026-08-27T05:00:00Z','2026-09-13T01:00:00Z','2026-09-25T07:00:00Z'])
    bins=np.searchsorted(cuts,times,side='right')-1
    train=outer['train'];eligible=[];folds=[]
    for block in range(3):
        candidates=[i for i in train if bins[i]==block]
        crossing={groups[i] for i in candidates if len({bins[j] for j in train if groups[j]==groups[i]})>1}
        predictions=[i for i in candidates if groups[i] not in crossing]
        split=first_stage_split(info,train,predictions)
        folds.append({'id':f'fold-{block}','split':split,'prediction_indices':predictions,
                      'excluded_boundary_indices':[i for i in train if i not in split['train']+split['validation']+predictions],
                      'artifact_directory':f'fold-{block}','role':'chronological OOF training overlays'})
        eligible+=predictions
    # This model's selection labels are inside the original training period.
    evaluation=sorted(outer['validation']+outer['test'])
    folds.append({'id':'fold-3','split':first_stage_split(info,train,evaluation),
                  'prediction_indices':evaluation,'artifact_directory':'fold-3',
                  'role':'training-only selected first stage for outer validation/test',
                  'excluded_boundary_indices':[]})
    if len(set(eligible))!=len(eligible): raise ValueError('Duplicate OOF predictions')
    design={'dataset_sha256':info['sha256'],'provisional':True,'source_schema':'original-five-feature',
        'source':{k:info[k] for k in ['sha256','times','episodes','feature_names','horizons_hours','history_hours']},
        'outer_split':outer,'second_stage_train':sorted(eligible),
        'warmup_or_oof_boundary_excluded':[i for i in train if i not in eligible],
        'folds':folds,'reference':reference,
        'configuration':{'epochs':100,'seed':550,'lr':.003,'weight_decay':1e-4,'batch_size':8,
                         'hidden_channels':32,'n_modes':[12,12],'output_channels':4},
        'input_channels':{'satellite':6,'direct':36,'overlay':10},
        'target_definition':'one-hour mm accumulations ending at +1h and +3h, not a three-hour total',
        'label_availability':'24h retrospective embargo; Pass2 receipt times not reconstructed',
        'prediction_validity':'finite output and any valid historical numerical feature at pixel; support rule unvalidated',
        'prior_test_exposure':'Numerical reference already evaluated this test; later comparisons are not independent confirmation.',
        'persistence':'Unavailable: archive does not establish causal MRMS Pass2 receipt at issuance.',
        'fairness':'All three satellite backbones use identical OOF-eligible training rows, validation/test rows and budgets; numerical reference used 1405 training rows.',
        'final_first_stage_reason':'Original reference checkpoint used outer validation for epoch selection; cannot supply clean outer-validation overlays.'}
    plan={'design':design,'manifest_id':'','base':'numerical-fix e0a92f9; models 61615c1',
          'remote_root':'/scratch/mk2147/cs550-numerical-fix/experiments/comparison-v1',
          'local_root':'data/runs/comparisons/comparison-v1',
          'stages':{k:{'status':'not_started'} for k in ['prepare']+[f'fold-{i}' for i in range(4)]+
                    ['satellite','direct','overlay','summary']}}
    plan['manifest_id']=plan_id(plan)
    for stage,details in plan['stages'].items():
        details['expected_artifacts']=[stage+'/completion.json']
        if stage.startswith('fold-'): details['expected_artifacts'] += [stage+'/model.pt',stage+'/predictions.npz',stage+'/provenance.json']
        elif stage in ['satellite','direct','overlay']: details['expected_artifacts'] += [stage+'/model.pt',stage+'/fit_complete.json']
        elif stage=='summary': details['expected_artifacts'] += ['summary/results.json','summary/performance.csv','summary/oof-verification.json']
    return plan


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--reference-dir',default='data/runs/numerical-fix/job-64567986')
    parser.add_argument('--output',default='experiments/comparison_manifest.json')
    args=parser.parse_args();folder=Path(args.reference_dir)
    state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
    outer=json.loads((folder/'splits.json').read_text())
    reference={'job_id':'64567986','checkpoint_sha256':(folder/'checkpoint.sha256').read_text().split()[0],
        'remote_directory':'/scratch/mk2147/cs550-numerical-fix/data/runs/job-64567986',
        'local_directory':str(folder),'rerun':False}
    plan=make_plan(state['metadata']['dataset'],outer,reference)
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps({'matched_train':len(plan['design']['second_stage_train']),
        'folds':[{f['id']:{k:len(f['split'][k]) for k in ['train','validation','test']}} for f in plan['design']['folds']]}))


if __name__=='__main__': main()
