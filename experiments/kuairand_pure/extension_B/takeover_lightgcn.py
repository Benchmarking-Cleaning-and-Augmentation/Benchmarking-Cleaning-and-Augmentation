"""A takes over exactly Pure random_drop x LightGCN x training seeds 1,2,3.

Uses the unchanged ready Pure lock and B's existing seed-label adapter. No BPR,
SASRec, Baby Products, protocol changes or re-editing are included.
"""
import argparse,contextlib,fcntl,gc,json,os,platform,shutil,subprocess,sys,tarfile,time
from pathlib import Path
PURE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PURE));sys.path.insert(0,str(Path(__file__).resolve().parent))
import train,protocol_lock
from common import DATA,RUNTIME,ROOT,save_json,sha,csv
from run_seed import labelled_training_seed
import pandas as pd
PUBLIC=PURE/'results/extension_B'
TAKEOVER=RUNTIME/'takeover_B_LightGCN'

def paths(seed):
    name=f'random_drop-LightGCN-s{seed}'
    run=RUNTIME/('runs' if seed==1 else 'extension')/name
    result=PURE/'results/session_B' if seed==1 else PUBLIC
    return name,run,result

def validate(seed,lock):
    name,run,result=paths(seed);m=json.loads((run/'manifest.json').read_text())
    if m.get('state')!='completed' or not m.get('training_completed') or not m.get('evaluation_completed') or m.get('exit_code')!=0:raise ValueError('run not fully completed')
    if m.get('smoke') or m['model']!='LightGCN' or m['method']!='random_drop' or m['seed']!=seed:raise ValueError('scope/seed mismatch')
    if m['lock_sha256']!=sha(PURE/'protocol-lock.json') or m['locked_code_commit']!=lock['code_commit']:raise ValueError('base lock mismatch')
    if m['edited_train_sha256']!=lock['inputs']['edits']['random_drop/train_edited.csv']:raise ValueError('fixed B edit changed')
    config=json.loads((run/'resolved_config.json').read_text())
    if config['seed']!=seed:raise ValueError('effective model seed mismatch')
    if not 0<m['best_epoch']<=m['epochs_trained']<=300 or m['best_epoch']%5:raise ValueError('checkpoint epoch')
    for file,h in m['outputs'].items():
        if sha(run/file)!=h:raise ValueError('output changed '+file)
    metrics=json.loads((run/'metrics.json').read_text())
    for source in ['standard_valid','standard_test','random_test']:
        support=lock['data_summary']['splits'][source]['warm']
        for k in ['events','users','positives','negatives']:
            if metrics[source][k]!=support[k]:raise ValueError('evaluation population changed')
    frame=pd.read_csv(run/'metrics.csv')
    if set(frame.seed)!={seed}:raise ValueError('CSV seed label')
    return m,metrics,frame

def collect(lock):
    weights={};frames=[];rows=[]
    for seed in [1,2,3]:
        name,run,result=paths(seed)
        if not (run/'manifest.json').exists():continue
        m=json.loads((run/'manifest.json').read_text())
        if m.get('state')!='completed':continue
        m,metrics,frame=validate(seed,lock)
        for f in ['manifest.json','metrics.json','metrics.csv','epochs.csv','resolved_config.json']:
            shutil.copyfile(run/f,result/(name+'.'+f))
        package=TAKEOVER/(name+'.tar.gz')
        if not package.exists():
            temporary=package.with_suffix('.partial')
            with tarfile.open(temporary,'w:gz') as t:
                for f in ['best.pth','manifest.json','resolved_config.json']:t.add(run/f,arcname=name+'/'+f)
            temporary.replace(package)
        weights[str(seed)]={'status':'not_uploaded','checkpoint_sha256':m['checkpoint_sha256'],
            'archive_sha256':sha(package),'archive_bytes':package.stat().st_size,'local_archive':str(package)}
        frames.append(frame);rows.append({'seed':seed,'best_epoch':m['best_epoch'],'epochs_trained':m['epochs_trained'],
            'standard_test_GAUC':metrics['standard_test']['user_weighted_auc'],
            'random_test_GAUC':metrics['random_test']['user_weighted_auc'],'elapsed_seconds':m['elapsed_seconds']})
    if frames:
        all_metrics=pd.concat(frames,ignore_index=True);csv(all_metrics,PUBLIC/'takeover-LightGCN-per-seed.csv')
        if all_metrics.duplicated(['seed','eval_source','metric','K']).any():raise ValueError('duplicate result')
        aggregate=all_metrics.groupby(['eval_source','metric','K'],dropna=False).value.agg(n='count',mean='mean',std='std').reset_index()
        csv(aggregate,PUBLIC/'takeover-LightGCN-mean-std.csv')
    csv(pd.DataFrame(rows),PUBLIC/'takeover-LightGCN-summary.csv');save_json(PUBLIC/'takeover-LightGCN-weights.json',weights)
    return len(rows)

def publish():
    roots=['experiments/kuairand_pure/results/session_B','experiments/kuairand_pure/results/extension_B']
    existing=[p for p in roots if (ROOT/p).exists()]
    subprocess.run(['git','add','--',*existing],cwd=ROOT,check=True)
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
    if any(not any(p.startswith(base+'/') for base in roots) for p in staged):raise ValueError('unrelated staged changes')
    if staged:subprocess.run(['git','commit','-m','Record Pure B LightGCN takeover training progress and results'],cwd=ROOT,check=True)
    for _ in range(5):
        if subprocess.run(['git','push','origin','HEAD:youngmin'],cwd=ROOT).returncode==0:return
        remote=subprocess.check_output(['git','ls-remote','--heads','origin','youngmin'],cwd=ROOT,text=True).split()[0]
        import re
        if not re.fullmatch('[0-9a-f]{40}',remote):raise ValueError('invalid remote ref')
        subprocess.run(['git','fetch','origin',remote],cwd=ROOT,check=True);subprocess.run(['git','merge','--no-edit',remote],cwd=ROOT,check=True)
        protocol_lock.verify(PURE/'protocol-lock.json')
    raise RuntimeError('publication failed; local results retained')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dry-run',action='store_true');p.add_argument('--publish',action='store_true');a=p.parse_args()
    if a.dry_run:print(json.dumps([dict(dataset='KuaiRand-Pure',method='random_drop',model='LightGCN',training_seed=s,edit_seed=1) for s in [1,2,3]],indent=2));return
    if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()!='youngmin':raise ValueError('youngmin required')
    PUBLIC.mkdir(parents=True,exist_ok=True);TAKEOVER.mkdir(parents=True,exist_ok=True)
    statefile=PUBLIC/'takeover-LightGCN-status.json'
    state=json.loads(statefile.read_text()) if statefile.exists() else {'scope':'Pure only; random_drop x LightGCN x seeds 1,2,3','owner':'session A takeover from B','edit_seed':1,'planned_runs':3,'runs':{}}
    with (RUNTIME/'.machine-queue.lock').open('w') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);handle.write(str(os.getpid()));handle.flush()
        lock=protocol_lock.verify(PURE/'protocol-lock.json')
        save_json(PUBLIC/'takeover-LightGCN-environment.json',{'python':sys.version,'platform':platform.platform(),'threads':4,'device':'cpu','allocator_env':{k:os.environ.get(k) for k in ['LD_PRELOAD','MALLOC_CONF','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']},'base_lock_sha256':sha(PURE/'protocol-lock.json'),'B_adapter_sha256':sha(Path(__file__).parent/'run_seed.py'),'takeover_adapter_sha256':sha(__file__)})
        for seed in [1,2,3]:
            protocol_lock.verify(PURE/'protocol-lock.json');name,run,result=paths(seed);result.mkdir(parents=True,exist_ok=True)
            if (run/'manifest.json').exists():
                prior=json.loads((run/'manifest.json').read_text())
                if prior.get('state')=='completed':validate(seed,lock);state['runs'][name]=dict(state='completed',reused=True);save_json(statefile,state);continue
                raise ValueError('partial prior run requires explicit review; preserving it: '+str(run))
            state.update(state='running',current=name);state['runs'][name]=dict(state='running',started=time.time(),seed=seed);save_json(statefile,state)
            identity={'lock_sha256':sha(PURE/'protocol-lock.json'),'locked_code_commit':lock['code_commit'],
                'inputs_signature':lock['inputs_signature'],'seed_requested':seed,'edit_seed':1,
                'extension_adapter_sha256':sha(Path(__file__).parent/'run_seed.py'),'takeover_adapter_sha256':sha(__file__),
                'execution_owner':'A takeover from B','seed_extension':seed!=1}
            print('START',name,flush=True)
            try:
                context=labelled_training_seed(seed) if seed!=1 else contextlib.nullcontext()
                with context,(result/(name+'.log.txt')).open('a',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                    train.execute('LightGCN','random_drop',DATA,RUNTIME/'edits',run,'cpu',False,identity,result/(name+'.manifest.json'))
                m,_,_=validate(seed,lock)
                state['runs'][name]=dict(state='completed',seed=seed,exit_code=0,best_epoch=m['best_epoch'],epochs_trained=m['epochs_trained'],elapsed_seconds=m['elapsed_seconds'])
                state['completed_runs']=collect(lock);save_json(statefile,state)
                if a.publish:publish()
                print('COMPLETED',name,flush=True)
            except Exception as e:
                state.update(state='failed',error=repr(e));state['runs'][name].update(state='failed',error=repr(e));save_json(statefile,state)
                if a.publish:publish()
                raise
            finally:gc.collect()
        state.update(state='completed',current=None,completed_runs=collect(lock));save_json(statefile,state)
        if a.publish:publish()

if __name__=='__main__':main()
