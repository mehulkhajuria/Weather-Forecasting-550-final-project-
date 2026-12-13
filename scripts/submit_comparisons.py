"""Submit once; reconcile once on resume. No polling, installations, or login-node compute."""
import argparse
import hashlib
import json
import re
import shlex
import subprocess
from pathlib import Path

SOURCE_FILES=['comparison_plan.py','comparison_experiments.py','comparison_results.py','numerical_runtime.py',
              'numerical_splits.py','inspect_processed_data.py','amarel_comparisons.sbatch']
STAGES=['prepare']+[f'fold-{i}' for i in range(4)]+['satellite','direct','overlay','summary']
ACTIVE={'PENDING','RUNNING','CONFIGURING','COMPLETING','REQUEUED'}


def ssh(command):
    return subprocess.run(['ssh','-o','StrictHostKeyChecking=yes','-o','BatchMode=yes','amarel',command],
                          text=True,capture_output=True,check=True).stdout


def save(path,plan):
    path.write_text(json.dumps(plan,indent=2)+'\n')


def expand_accounting(states):
    """SLURM compresses pending array tasks, including dependency-blocked tasks."""
    expanded=dict(states)
    for ident,details in states.items():
        match=re.fullmatch(r'(\d+)_\[([\d,%-]+)\]',ident)
        if not match: continue
        for part in match[2].split('%')[0].split(','):
            ends=[int(n) for n in part.split('-')]
            for index in range(ends[0],ends[-1]+1):
                expanded.setdefault(f'{match[1]}_{index}',details)
    return expanded


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--manifest',default='experiments/comparison_manifest.json')
    parser.add_argument('--reconcile',action='store_true',help='One bulk artifact/accounting check, then exit')
    parser.add_argument('--resume',action='store_true',help='Reconcile and submit only unfinished, inactive stages')
    parser.add_argument('--correction',help='Required to retry a failed prerequisite; explain the actual fix')
    args=parser.parse_args();path=Path(args.manifest);plan=json.loads(path.read_text());root=plan['remote_root']
    if not root.startswith('/scratch/mk2147/cs550-numerical-fix/experiments/'):
        raise ValueError('Unexpected experiment directory')
    if args.reconcile or args.resume:
        # Small JSON receipts and filesystem metadata only. No hashes/model loading on login nodes.
        code="""import json,pathlib
r=pathlib.Path(ROOT);out={}
for stage in STAGES:
 p=r/stage/'completion.json';s=r/stage/'status.json'
 if p.exists():
  d=json.loads(p.read_text());d['files_present']=all((r/stage/n).exists() and (r/stage/n).stat().st_size==v['bytes'] for n,v in d['artifacts'].items());out[stage]=d
 elif s.exists(): out[stage]=json.loads(s.read_text())
print(json.dumps(out))
""".replace('ROOT',repr(root)).replace('STAGES',repr(STAGES))
        command='python3.12 -c '+shlex.quote(code)
        snapshots=json.loads(ssh(command))
        known=list({str(v['job_id']) for v in plan['stages'].values() if v.get('job_id')})
        states={}
        if known:
            raw=ssh('sacct -n -P -j '+','.join(known)+' --format=JobID%40,State%32,ExitCode')
            for line in raw.splitlines():
                values=line.split('|')
                if len(values)>=3: states[values[0]]={'state':values[1].split()[0],'exit_code':values[2]}
        states=expand_accounting(states)
        for stage,details in plan['stages'].items():
            snapshot=snapshots.get(stage,{})
            if snapshot.get('status')=='completed_verified':
                if snapshot.get('manifest_id')!=plan['manifest_id'] or not snapshot.get('files_present'):
                    raise ValueError('Receipt design/files mismatch: '+stage)
                details.update(status='completed_verified',receipt=snapshot)
            else:
                ident=str(details.get('job_id',''))
                if 'array_index' in details: ident+='_'+str(details['array_index'])
                actual=states.get(ident,states.get(str(details.get('job_id'))))
                if actual:
                    details['slurm']=actual
                    if actual['state'] in ACTIVE: details['status']='running' if actual['state']=='RUNNING' else 'submitted'
                    elif actual['state']!='COMPLETED' or snapshot.get('status')=='failed': details.update(status='failed',failure=snapshot)
                    else: details.update(status='failed',failure={'reason':'Job completed without verified completion receipt'})
        plan['last_reconciliation']={'job_states':states};save(path,plan)
        if all(s['status']=='completed_verified' for s in plan['stages'].values()):
            local=Path(plan['local_root']);local.mkdir(parents=True,exist_ok=True)
            if not plan.get('results_retrieved'):
                folders=[root+'/'+s for s in STAGES if s!='prepare']
                subprocess.run(['scp','-r','-o','StrictHostKeyChecking=yes','-o','BatchMode=yes',
                                *['amarel:'+f for f in folders],str(local)],check=True)
                subprocess.run(['scp','-o','StrictHostKeyChecking=yes','-o','BatchMode=yes',
                                'amarel:'+root+'/completion_manifest.json',str(local)],check=True)
                # Final local artifact integrity check, once after transfer.
                for stage in STAGES[1:]:
                    receipt=json.loads((local/stage/'completion.json').read_text())
                    for name,v in receipt['artifacts'].items():
                        with (local/stage/name).open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
                        if digest!=v['sha256']: raise ValueError('Transferred artifact checksum mismatch')
                plan['results_retrieved']=True;save(path,plan)
            print('All stages completed, outputs retrieved and hashes verified.');return
        if args.reconcile:
            print(json.dumps({k:v['status'] for k,v in plan['stages'].items()},indent=2));return
        failed=[k for k,v in plan['stages'].items() if v['status']=='failed']
        if failed and not args.correction:
            raise ValueError('Read the failed-stage logs, then supply --correction before retrying: '+','.join(failed))
        if failed and args.correction:
            failed_jobs={str(v.get('job_id')) for v in plan['stages'].values() if v['status']=='failed'}
            blocked=set()
            for _ in range(4):
                for details in plan['stages'].values():
                    actual=details.get('slurm',{}).get('state')
                    if actual=='PENDING' and any(str(d) in failed_jobs|blocked for d in details.get('dependencies',[])):
                        blocked.add(str(details['job_id']))
            # Cancel only jobs rendered impossible by a verified failed prerequisite.
            if blocked:
                ssh('scancel '+','.join(sorted(blocked)))
                for details in plan['stages'].values():
                    if str(details.get('job_id')) in blocked:
                        details.update(status='blocked',failure={'reason':'Failed prerequisite; cancelled dependency-pending job for corrected resume'})
                save(path,plan)
        # A live stage is never resubmitted or cancelled merely because it is queued.
        if any(v['status'] in ['running','submitted'] for v in plan['stages'].values()):
            print('Existing jobs still active/dependency-pending. Leave them with SLURM; inspect failed dependencies if recorded.');return
    elif any(v['status']!='not_started' for v in plan['stages'].values()):
        raise ValueError('Already submitted. Use --reconcile or --resume; do not submit duplicates.')
    sources=[Path('scripts')/f for f in SOURCE_FILES]
    digest=hashlib.sha256(b''.join(p.read_bytes() for p in sources)).hexdigest()[:16]
    code_dir=root+'/code/'+digest
    ssh('mkdir -p '+shlex.quote(code_dir)+' '+shlex.quote(root+'/logs'))
    subprocess.run(['scp','-o','StrictHostKeyChecking=yes','-o','BatchMode=yes',*map(str,sources),'amarel:'+code_dir+'/'],check=True)
    subprocess.run(['scp','-o','StrictHostKeyChecking=yes','-o','BatchMode=yes',str(path),'amarel:'+root+'/comparison_manifest.json'],check=True)
    env=f'ALL,CS550_COMPARISON_ROOT={root},CS550_CODE_DIR={code_dir}'
    base=f'sbatch --parsable --cpus-per-task=4 --mem=12G --export={env} --output={root}/logs/%x-%A_%a.log '
    script=code_dir+'/amarel_comparisons.sbatch'
    pending={k for k,v in plan['stages'].items() if v['status']!='completed_verified'}
    # One submission connection; afterok handles every wait. Arrays are capped at one GPU.
    lines=['set -e','p=""','f=""','m=""']
    if 'prepare' in pending:
        lines += ['p=$('+base+'--partition=main --time=00:15:00 --job-name=cs550-inputs '+script+' prepare)', 'echo prepare=$p']
    folds=[str(i) for i in range(4) if f'fold-{i}' in pending]
    if folds:
        lines += ['dep=""; if [ -n "$p" ]; then dep="--dependency=afterok:$p"; fi',
            'f=$('+base+'--partition=gpu --constraint=adalovelace --gres=gpu:1 --time=00:30:00 --job-name=cs550-oof --array='+','.join(folds)+'%1 $dep '+script+' fold)', 'echo folds=$f']
    models=[str(i) for i,s in enumerate(['satellite','direct','overlay']) if s in pending]
    if models:
        lines += ['dep=""; if [ -n "$f" ]; then dep="--dependency=afterok:$f"; elif [ -n "$p" ]; then dep="--dependency=afterok:$p"; fi',
            'm=$('+base+'--partition=gpu --constraint=adalovelace --gres=gpu:1 --time=00:30:00 --job-name=cs550-models --array='+','.join(models)+'%1 $dep '+script+' models)', 'echo models=$m']
    if 'summary' in pending:
        lines += ['dep=""; if [ -n "$m" ]; then dep="--dependency=afterok:$m"; elif [ -n "$f" ]; then dep="--dependency=afterok:$f"; fi',
            's=$('+base+'--partition=gpu --constraint=adalovelace --gres=gpu:1 --time=00:30:00 --job-name=cs550-results $dep '+script+' summary)', 'echo summary=$s']
    process=subprocess.run(['ssh','-o','StrictHostKeyChecking=yes','-o','BatchMode=yes','amarel','\n'.join(lines)],text=True,capture_output=True)
    ids={}
    for line in process.stdout.splitlines():
        if '=' in line:
            key,value=line.strip().split('=',1)
            if key in ['prepare','folds','models','summary']: ids[key]=value.split(';')[0]
    for stage in pending:
        group='folds' if stage.startswith('fold-') else 'models' if stage in ['satellite','direct','overlay'] else stage
        if group not in ids: continue
        details=plan['stages'][stage];details.update(status='submitted',job_id=ids[group],code_version=digest)
        if group=='folds': details['array_index']=int(stage[-1])
        if group=='models': details['array_index']=['satellite','direct','overlay'].index(stage)
        details['dependencies']=[ids[k] for k in (['prepare'] if group=='folds' else ['folds'] if group=='models' else ['models'] if group=='summary' else []) if k in ids]
    plan.setdefault('submission_history',[]).append({'jobs':ids,'code_version':digest,'correction':args.correction})
    save(path,plan)
    # Persist scheduler IDs remotely without overwriting the frozen scientific design.
    subprocess.run(['scp','-o','StrictHostKeyChecking=yes','-o','BatchMode=yes',str(path),'amarel:'+root+'/comparison_manifest.json'],check=True)
    print(json.dumps(ids,indent=2))
    if process.returncode: raise RuntimeError(process.stderr or 'Partial submission; recorded IDs retained')


if __name__=='__main__': main()
