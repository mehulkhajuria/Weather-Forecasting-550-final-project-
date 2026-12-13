"""Explicit chronological splits with window purging and whole episode groups."""
import argparse
import json
from pathlib import Path
import numpy as np
from numerical_runtime import load_data, utc_seconds


def validate_split(info, split):
    if split['dataset_sha256'] != info['sha256']:
        raise ValueError('Split/dataset checksum mismatch')
    times=utc_seconds(info['times']); groups=np.asarray(info['episodes'])
    partitions=[split[k] for k in ['train','validation','test']]
    if any(not v for v in partitions): raise ValueError('Every partition must be nonempty')
    joined=sum(partitions,[])
    if len(set(joined))!=len(joined) or min(joined)<0 or max(joined)>=len(times):
        raise ValueError('Split indices overlap or are out of range')
    if any(v!=sorted(v) for v in partitions): raise ValueError('Partitions must be chronological')
    delay=split['target_availability_embargo_hours']
    if delay<0: raise ValueError('Target availability embargo must be nonnegative')
    for early,late in zip(partitions,partitions[1:]):
        # Earliest numerical source is t-2h-90m. Latest target ends at t+3h.
        if times[max(early)]+np.timedelta64(3+delay,'h')>=times[min(late)]-np.timedelta64(210,'m'):
            raise ValueError('History/target/label-availability windows overlap')
        if set(groups[early]) & set(groups[late]): raise ValueError('Episode groups cross partitions')
    if set(groups[partitions[0]]) & set(groups[partitions[2]]):
        raise ValueError('An episode appears in training and test')


def create_split(info, train_before, validation_before, embargo_hours):
    times=utc_seconds(info['times']); groups=np.asarray(info['episodes'])
    cuts=utc_seconds([train_before,validation_before])
    if cuts[0]>=cuts[1] or embargo_hours<0: raise ValueError('Invalid cutoffs or embargo')
    raw=np.searchsorted(cuts,times,side='right')
    keep=np.ones(len(times),dtype=bool)
    for group in np.unique(groups):
        members=groups==group
        if len(np.unique(raw[members]))>1: keep[members]=False
    for cut in cuts:
        keep &= ~((times+np.timedelta64(3+embargo_hours,'h')>=cut)&
                  (times-np.timedelta64(210,'m')<=cut))
    split={'dataset_sha256':info['sha256'],'train_before':train_before,
           'validation_before':validation_before,'target_availability_embargo_hours':embargo_hours,
           'label_latency_limitation':'MRMS Pass2 receipt latency is not reconstructed; embargo is an explicit retrospective choice',
           'window_rule':'history includes t-2h-90m; targets end at t+3h; whole crossing episode groups excluded',
           'train':np.flatnonzero(keep&(raw==0)).tolist(),
           'validation':np.flatnonzero(keep&(raw==1)).tolist(),
           'test':np.flatnonzero(keep&(raw==2)).tolist(),
           'excluded':np.flatnonzero(~keep).tolist()}
    validate_split(info,split)
    return split


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--data',default='data/processed/supervised.npz')
    p.add_argument('--train-before',required=True,help='UTC date confirmed by the model team')
    p.add_argument('--validation-before',required=True)
    p.add_argument('--target-embargo-hours',required=True,type=int)
    p.add_argument('--output',required=True)
    args=p.parse_args(); _,_,info=load_data(args.data)
    split=create_split(info,args.train_before,args.validation_before,args.target_embargo_hours)
    Path(args.output).write_text(json.dumps(split,indent=2))
    print(json.dumps({k:len(split[k]) for k in ['train','validation','test','excluded']}))


if __name__=='__main__': main()
