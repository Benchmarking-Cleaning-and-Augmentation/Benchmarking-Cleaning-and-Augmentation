"""One local sequential queue; plan-driven session scope, lock-gated full runs."""
import argparse, contextlib, fcntl, gc, json, os, platform, sys, time
from pathlib import Path
from common import DATA, HERE, ROOT, RUNTIME, csv, files_under, git_commit, save_json, sha

def queue(shard):
    plan=json.loads((HERE/'plan.json').read_text()); session=plan['sessions'][shard]
    return [{'shard':shard,'method':session['method'],'model':m,'seed':plan['seed']} for m in session['backbones']]

def cgroup_value(*paths):
    """Environment record only: cgroup v2 and v1 hosts expose different files; never let a missing one stop a run."""
    for p in paths:
        try: return Path(p).read_text().strip()
        except OSError: pass
    return 'unavailable'

def audit_queue():
    runs=[r for shard in 'ABCDEFGHIJKL' for r in queue(shard)]
    if len(runs)!=18 or len({(r['method'],r['model'],r['seed']) for r in runs})!=18: raise ValueError('invalid queue')
    if any(len(queue(s))!=(2 if s<='F' else 1) for s in 'ABCDEFGHIJKL'): raise ValueError('session allocation')
    return runs

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--shard',choices=list('ABCDEFGHIJKL'),required=True)
    p.add_argument('--dry-run',action='store_true'); p.add_argument('--device',default='cpu')
    p.add_argument('--smoke',action='store_true',help='two full-data epochs, separate smoke outputs; A baseline models only')
    a=p.parse_args(); audit_queue(); jobs=queue(a.shard)
    if a.smoke and a.shard!='A': p.error('common full-data smoke belongs to A')
    if a.dry_run:
        print(json.dumps({'planned_runs':jobs,'lock_required':not a.smoke,'training_started':False},indent=2)); return
    RUNTIME.mkdir(parents=True,exist_ok=True)
    # A single flock excludes other sessions/queues on this filesystem as well.
    with (RUNTIME/'.machine-queue.lock').open('w') as handle:
        try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('another Pure queue is running on this machine')
        handle.write(str(os.getpid())); handle.flush()
        from protocol_lock import verify
        lock=None if a.smoke else verify(HERE/'protocol-lock.json')
        from train import execute
        result_dir=HERE/'results'/('smoke_A' if a.smoke else 'session_'+a.shard)
        result_dir.mkdir(parents=True,exist_ok=True)
        state_path=result_dir/'status.json'; status=json.loads(state_path.read_text()) if state_path.exists() else {'session':a.shard,'smoke':a.smoke,'runs':{}}
        save_json(result_dir/'environment.json',{'python':sys.version,'platform':platform.platform(),
            'cpu_max':cgroup_value('/sys/fs/cgroup/cpu.max'),
            'cpu_cfs_quota_period_v1':[cgroup_value('/sys/fs/cgroup/cpu/cpu.cfs_quota_us'),cgroup_value('/sys/fs/cgroup/cpu/cpu.cfs_period_us')],
            'cpu_affinity':len(os.sched_getaffinity(0)),
            'memory_max':cgroup_value('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory/memory.limit_in_bytes'),
            'device':a.device,'threads':4,'allocator_env':{k:os.environ.get(k) for k in ['LD_PRELOAD','MALLOC_CONF','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']}})
        failures=[]
        for job in jobs:
            if not a.smoke: verify(HERE/'protocol-lock.json')
            name=f"{job['method']}-{job['model']}-s1"; run=RUNTIME/('smoke' if a.smoke else 'runs')/name
            if status['runs'].get(name,{}).get('state')=='completed':
                manifest=json.loads((run/'manifest.json').read_text())
                if not a.smoke and manifest.get('lock_sha256')!=sha(HERE/'protocol-lock.json'): raise ValueError('completed run has different lock')
                if not all((run/f).exists() and sha(run/f)==expected for f,expected in manifest['outputs'].items()): raise ValueError('completed run artifacts changed')
                continue
            status['runs'][name]={'state':'running','started':time.time(),'run':str(run)}; save_json(state_path,status)
            print('START',name,'smoke='+str(a.smoke),flush=True)
            try:
                logpath=result_dir/(name+'.log.txt')
                with logpath.open('a',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                    identity={} if a.smoke else {'lock_sha256':sha(HERE/'protocol-lock.json'),'locked_code_commit':lock['code_commit'],'inputs_signature':lock['inputs_signature']}
                    manifest=execute(job['model'],job['method'],DATA,RUNTIME/'edits',run,a.device,a.smoke,identity,result_dir/(name+'.manifest.json'))
                # Only small metadata, metrics, and logs go into Git. Raw scores/weights stay runtime.
                import shutil
                for filename in ['manifest.json','metrics.json','metrics.csv','epochs.csv','resolved_config.json']:
                    shutil.copyfile(run/filename,result_dir/(name+'.'+filename))
                status['runs'][name]=manifest
            except Exception as e:
                status['runs'][name].update(state='failed',error=repr(e)); failures.append(name)
                save_json(state_path,status); raise
            finally: gc.collect()
            save_json(state_path,status); print('COMPLETED',name,flush=True)
        status['state']='failed' if failures else 'completed'; save_json(state_path,status)

if __name__=='__main__': main()
