"""BPR-only training-seed extension, following extension_L; locked edits remain seed 1.

This adapter does not change the independently reviewed pure-v1 code or its
18-run audit. Only model/sampler RNG changes. Every full run requires the
ready parent lock and exact shared code/data/random_drop inputs. Unrelated edits are audited separately.
"""
import argparse,contextlib,fcntl,json,os,platform,shutil,sys
from pathlib import Path
PURE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PURE))
import train
from verify_assignment import verify_assignment
from common import DATA,RUNTIME,save_json,sha

@contextlib.contextmanager
def labelled_training_seed(seed):
    """Same three substitutions as L: RNG config, manifest label, CSV label."""
    config,save,flatten=train.resolved_config,train.save_json,train.flatten_metrics
    note='User-scoped BPR-only run; training RNG varies; canonical seed-1 random_drop edit fixed; seed 2/3 are extensions'
    def resolved(model,device='cpu'):
        return {**config(model,device),'seed':seed}
    def labelled_save(path,value):
        if isinstance(value,dict) and value.get('dataset')=='KuaiRand-Pure':
            value=dict(value,seed=seed,extension=note)
        return save(path,value)
    def labelled_flatten(metrics,identity):
        return flatten(metrics,{**identity,'seed':seed})
    train.resolved_config,train.save_json,train.flatten_metrics=resolved,labelled_save,labelled_flatten
    try:yield
    finally:train.resolved_config,train.save_json,train.flatten_metrics=config,save,flatten

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=[1,2,3],required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();jobs=[{'method':'random_drop','model':m,'training_seed':a.seed,'edit_seed':1} for m in ['BPR']]
    if a.dry_run:print(json.dumps(jobs,indent=2));return
    RUNTIME.mkdir(parents=True,exist_ok=True)
    with (RUNTIME/'.machine-queue.lock').open('w') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);handle.write(str(os.getpid()));handle.flush()
        lock,verification=verify_assignment()
        result=PURE/'results'/('session_B' if a.seed==1 else 'extension_B');result.mkdir(parents=True,exist_ok=True)
        save_json(result/f'environment-s{a.seed}.json',{'python':sys.version,'platform':platform.platform(),'device':a.device,'training_seed':a.seed,'edit_seed':1,'adapter_sha256':sha(__file__),'allocator_env':{k:os.environ.get(k) for k in ['LD_PRELOAD','MALLOC_CONF','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']}})
        for job in jobs:
            lock,verification=verify_assignment()
            name=f'random_drop-{job["model"]}-s{a.seed}';run=RUNTIME/('runs' if a.seed==1 else 'extension')/name
            old=run/'manifest.json'
            if old.exists():
                d=json.loads(old.read_text())
                if d.get('state')=='completed':
                    assert d['seed']==a.seed and d['lock_sha256']==sha(PURE/'protocol-lock.json')
                    assert d['training_completed'] and d['evaluation_completed'] and d['exit_code']==0
                    assert all((run/f).is_file() and sha(run/f)==v for f,v in d['outputs'].items())
                    print('ALREADY COMPLETED',name,flush=True);continue
            identity={'lock_sha256':sha(PURE/'protocol-lock.json'),'locked_code_commit':lock['code_commit'],'inputs_signature':verification['assignment_inputs_signature'],'parent_inputs_signature':lock['inputs_signature'],'verification_scope':verification['scope'],'ignored_unrelated_edit_mismatches':verification['ignored_unrelated_edit_mismatches'],'seed_requested':a.seed,'edit_seed':1,'extension_adapter_sha256':sha(__file__)}
            print('START',name,flush=True)
            with labelled_training_seed(a.seed),(result/(name+'.log.txt')).open('a',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                train.execute(job['model'],'random_drop',DATA,RUNTIME/'edits',run,a.device,False,identity,result/(name+'.manifest.json'))
            for f in ['manifest.json','metrics.json','metrics.csv','epochs.csv','resolved_config.json']:shutil.copyfile(run/f,result/(name+'.'+f))
            d=json.loads(old.read_text());assert d['seed']==a.seed and d['state']=='completed'
            print('COMPLETED',name,flush=True)
if __name__=='__main__':main()
