"""Sequential seed 2/3 random_add × BPR/LightGCN, with explicit opt-in recovery."""
import argparse
import copy
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
DATA=Path('/workspace/inputs/CDs_and_Vinyl_benchmark_data/amazon_cds_and_vinyl')
CODE=ROOT/'code/method_coserec'
PY='/workspace/venvs/recsys/bin/python'
STATE=BASE/'training-status.json'
ENV=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MPLCONFIGDIR=str(BASE/'cache/matplotlib'))
state={};child=None

def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save():
    state['updated_at_utc']=now();tmp=STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(STATE)
def package():
    rc=subprocess.call([PY,str(BASE/'package_results.py')],env=ENV)
    if rc:state['packaging_error_exit_code']=rc;save()
def stop(sig,frame):
    if child is not None and child.poll() is None:child.terminate();child.wait()
    for entry in state.get('runs',{}).values():
        if entry['state'] in ('training','evaluating'):entry.update(state='interrupted',signal=sig,interrupted_at_utc=now())
    state['queue_state']='interrupted';save();package();raise SystemExit(128+sig)
def execute(cmd,entry,phase,env):
    global child
    entry.update(state=phase,phase_started_at_utc=now());entry.setdefault('commands',[]).append(cmd);save()
    with Path(entry['log']).open('a') as f:
        f.write('\nCOMMAND '+json.dumps(cmd)+'\n');f.flush()
        child=subprocess.Popen(cmd,cwd=CODE,env=env,stdout=f,stderr=subprocess.STDOUT)
        entry['pid']=child.pid;save();rc=child.wait();f.write('\nEXIT_CODE '+str(rc)+'\n')
    child=None;entry.update(exit_code=rc,phase_finished_at_utc=now());save();return rc

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    lock=(BASE/'.queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if STATE.exists():
        if not args.resume:raise SystemExit('Existing queue: inspect actual processes/state, then use --resume for interrupted work only.')
        state.update(json.loads(STATE.read_text()))
    else:
        state.update(shard='C',dataset='CDs_and_Vinyl',method='random_add',seeds=[2,3],planned_runs=4,new_runs=4,reused_runs=0,
                     queue_state='initializing',started_at_utc=now(),settings={'device':'cpu','epochs':300,'eval_step':5,'stopping_step':4,'selection_metric':'NDCG@20','train_batch_size':2048,'eval_batch_size':4096,'topk':50,'ks':[10,20,50],'budget_frac':0.05},runs={})
        for seed in [2,3]:
            intervention=BASE/'interventions'/f'random_add-s{seed}'
            manifest=json.loads((intervention/'manifest.json').read_text())
            assert manifest['seed']==seed and manifest['budget_requested']==manifest['n_edits_actual']==65251
            for model in ['BPR','LightGCN']:
                name=f'seed{seed}_{model}';run=BASE/'runs'/f'random_add-5pct-{model}-s{seed}'
                run.mkdir(parents=True,exist_ok=False)
                os.link(intervention/'train_edited.csv',run/'train_edited.csv')
                (run/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
                state['runs'][name]={'state':'pending','seed':seed,'backbone':model,'run_dir':str(run),
                     'log':str(BASE/'logs'/f'{name}.log'),'test_csv':str(BASE/'results'/f'{name}_test.csv'),
                     'edited_train_sha256':sha(intervention/'train_edited.csv'),'best_checkpoint':str(run/'recovery/best.pth'),
                     'recovery_checkpoint':str(run/'recovery/latest.pth')}
        save()
    (BASE/'logs').mkdir(exist_ok=True);(BASE/'results').mkdir(exist_ok=True)
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,stop)
    state['queue_state']='running';state['supervisor_pid']=os.getpid();save();package()
    for name,entry in state['runs'].items():
        run=Path(entry['run_dir']);result=Path(entry['test_csv'])
        if entry['state']=='completed':
            assert result.exists() and (run/'topk.csv').exists();continue
        if entry['state'] in ('training','evaluating','failed','interrupted'):
            if not args.resume:raise RuntimeError('Incomplete prior attempt requires explicit --resume')
            entry.setdefault('attempt_history',[]).append(copy.deepcopy({k:v for k,v in entry.items() if k!='attempt_history'}))
        for stale in ['exit_code','failed_at_utc','interrupted_at_utc','completed_at_utc','signal','pid','phase_finished_at_utc']:
            entry.pop(stale,None)
        entry['attempt']=len(entry.get('attempt_history',[]))+1
        env=dict(ENV);latest=Path(entry['recovery_checkpoint'])
        if latest.exists():env['CDS_ADDITIONAL_RESUME']=str(latest)
        entry['started_at_utc']=now()
        cmd=[PY,str(BASE/'backbone_entry.py'),'--data',str(DATA),'--run',str(run),'--backbone',entry['backbone'],
             '--seed',str(entry['seed']),'--config',str(CODE/'config'/f'{entry["backbone"].lower()}.yaml'),
             '--device','cpu','--epochs','300','--eval_step','5','--stopping_step','4','--topk','50']
        print('START',name,now(),flush=True);rc=execute(cmd,entry,'training',env)
        if rc==0:rc=execute([PY,str(CODE/'src/evaluate.py'),'--data',str(DATA),'--run',str(run),'--results',str(result),'--ks','10','20','50'],entry,'evaluating',env)
        if rc==0 and result.exists() and (run/'topk.csv').exists():
            entry.update(state='completed',completed_at_utc=now(),topk_sha256=sha(run/'topk.csv'))
        else:
            entry.update(state='failed',failed_at_utc=now());state['queue_state']='failed';save();package()
            print('FAILED',name,rc,flush=True);return
        save();package();print('COMPLETED',name,now(),flush=True)
    state['queue_state']='completed';state['finished_at_utc']=now();save();package()
    print('ALL FOUR ADDITIONAL RUNS COMPLETED',now(),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        if state:
            state['queue_state']='failed';state['supervisor_error']=repr(exc);save()
        raise
