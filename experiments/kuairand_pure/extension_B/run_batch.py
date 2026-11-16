"""Run B's Pure seeds 1/2/3, then Baby training seeds 2/3, without overlap.

Any nonzero prerequisite or job exit blocks all later phases. This does not
modify lock/code/config nor mark pending runs as completed.
"""
import argparse,fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
PURE=ROOT/'experiments/kuairand_pure'
RUNTIME=ROOT/'runs/kuairand_pure/session_B_batch'
PY=sys.executable

def save(value):
    p=RUNTIME/'status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)

def publish_results(state):
    destination=PURE/'results/extension_B'
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'batch-status.json').write_text(json.dumps(state,indent=2)+'\n')
    shutil.copyfile(RUNTIME/'queue.log.txt',destination/'batch-queue.log.txt')
    paths=['experiments/kuairand_pure/results/session_B','experiments/kuairand_pure/results/extension_B','experiments/baby_products/results/extension_B']
    subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True)
    staged=subprocess.run(['git','diff','--cached','--quiet'],cwd=ROOT).returncode
    if staged:
        subprocess.run(['git','commit','-m','Archive B Pure seeds 1-3 and Baby training seeds 2-3'],cwd=ROOT,check=True)
    for attempt in range(3):
        if subprocess.run(['git','push','origin','youngmin'],cwd=ROOT).returncode==0:return
        if subprocess.run(['git','diff','--quiet'],cwd=ROOT).returncode:break
        subprocess.run(['git','fetch','origin','youngmin'],cwd=ROOT,check=True)
        subprocess.run(['git','rebase','origin/youngmin'],cwd=ROOT,check=True)
    raise RuntimeError('training completed but Git publication needs attention')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dry-run',action='store_true');p.add_argument('--wait-for-inputs',action='store_true');a=p.parse_args()
    commands=[('verify_pure',[PY,str(PURE/'protocol_lock.py'),'verify']),
        ('pure_s1',[PY,str(PURE/'run_experiments.py'),'--shard','B','--device','cpu']),
        *[(f'pure_s{s}',[PY,str(PURE/'extension_B/run_seed.py'),'--seed',str(s),'--device','cpu']) for s in [2,3]],
        *[(f'baby_s{s}',[PY,str(PURE/'extension_B/run_baby_seed.py'),'--seed',str(s),'--device','cpu']) for s in [2,3]]]
    if a.dry_run:print(json.dumps(commands,indent=2));return
    RUNTIME.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    with (RUNTIME/'.batch.lock').open('w') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state={'scope':'session B random_drop BPR and LightGCN only','policy':'training seeds vary; seed-1 edit input fixed','state':'running','started':time.time(),'planned_training_runs':10,'phases':{}}
        save(state)
        for name,cmd in commands:
            state['phases'][name]={'state':'running','started':time.time(),'command':cmd};save(state)
            with (RUNTIME/(name+'.log.txt')).open('a',buffering=1) as log:
                rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
                while rc and name=='verify_pure' and a.wait_for_inputs:
                    state.update(state='waiting_for_verified_inputs',blocked_phase=name)
                    state['phases'][name].update(state='waiting',last_check=time.time(),exit_code=rc);save(state)
                    print('WAITING for complete canonical ready lock; no training started',flush=True)
                    time.sleep(60)
                    rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
                if name=='verify_pure' and rc==0:
                    state.update(state='running');state.pop('blocked_phase',None)
            state['phases'][name].update(state='completed' if rc==0 else 'blocked_or_failed',exit_code=rc,finished=time.time());save(state)
            if rc:
                state.update(state='blocked_or_failed',blocked_phase=name,finished=time.time());save(state)
                print('BLOCKED',name,'exit_code',rc,flush=True);return rc
            print('COMPLETED',name,flush=True)
        state.update(state='completed',finished=time.time(),publication='pending');save(state)
        try:
            publish_results(state)
            state['publication']='pushed'
        except Exception as error:
            state.update(publication='needs_attention',publication_error=repr(error))
        save(state)
    return 0
if __name__=='__main__':sys.exit(main())
