"""Baby B extension: frozen seed-1 random_drop edit; model seeds 2 and 3."""
import argparse,fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'runs/baby_products';DATA=ROOT/'data/amazon_baby_products';CODE=BASE/'code/method_coserec'
RESULT=ROOT/'experiments/baby_products/results/extension_B'
sys.path.insert(0,str(ROOT/'experiments/kuairand_pure'))
from common import save_json,sha

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,choices=[2,3],required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
    original=ROOT/'experiments/baby_products/results/session_B/manifests/random_drop-5pct-BPR-s1.json'
    source=BASE/'interventions/random_drop-s1/train_edited.csv'
    expected=json.loads((ROOT/'experiments/baby_products/results/session_B/edited-train-sha256.json').read_text())['random_drop-s1']
    assert sha(source)==expected,'frozen Baby edit changed'
    runtime=BASE/'extension_B';runtime.mkdir(parents=True,exist_ok=True);RESULT.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',MPLCONFIGDIR=str(BASE/'.mpl'))
    with (BASE/'.extension-B.lock').open('w') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state_path=RESULT/f'status-s{a.seed}.json';status={'state':'running','training_seed':a.seed,'edit_seed':1,'runs':{}};save_json(state_path,status)
        for model in ['BPR','LightGCN']:
            name=f'random_drop-5pct-{model}-s{a.seed}';run=runtime/name;run.mkdir(parents=True,exist_ok=True);result=run/'metrics.csv'
            manifest_path=run/'manifest.json'
            if result.exists() and manifest_path.exists():
                d=json.loads(manifest_path.read_text())
                if d.get('extension_state')=='completed':
                    assert d['backbone_seed']==a.seed and sha(run/'train_edited.csv')==expected
                    assert all(sha(run/f)==v for f,v in d['extension_outputs'].items())
                    status['runs'][name]={'state':'completed','reused':True};save_json(state_path,status);continue
            if not (run/'train_edited.csv').exists():os.link(source,run/'train_edited.csv')
            assert sha(run/'train_edited.csv')==expected
            edit=json.loads(original.read_text())
            edit={k:v for k,v in edit.items() if k not in ['run_name','backbone','backbone_seed','best_epoch','best_valid_score','best_valid_result']}
            edit.update(seed=a.seed,edit_seed=1,training_seed=a.seed,extension_note='Model RNG seed extension; original seed-1 random_drop edit frozen',edited_train_sha256=expected)
            save_json(manifest_path,edit)
            train=[sys.executable,str(CODE/'src/run_backbone.py'),'--data',str(DATA),'--run',str(run),'--backbone',model,'--seed',str(a.seed),'--topk','50','--config',str(CODE/'config'/f'{model.lower()}.yaml'),'--device',a.device,'--eval_step','5','--stopping_step','4']
            evaluate=[sys.executable,str(CODE/'src/evaluate.py'),'--data',str(DATA),'--run',str(run),'--results',str(result),'--ks','10','20','50']
            status['runs'][name]={'state':'running','started':time.time(),'command':train};save_json(state_path,status)
            print('START',name,flush=True)
            with (RESULT/(name+'.log.txt')).open('a',buffering=1) as log:
                rc=subprocess.run(train,cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
                if rc==0:
                    if result.exists():raise RuntimeError('refuse appending duplicate evaluation CSV')
                    rc=subprocess.run(evaluate,cwd=CODE,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
            status['runs'][name].update(state='completed' if rc==0 else 'failed',exit_code=rc,finished=time.time());save_json(state_path,status)
            if rc:raise RuntimeError(f'{name} failed, exit {rc}')
            assert (run/'topk.csv').exists() and result.exists()
            d=json.loads(manifest_path.read_text());d.update(extension_state='completed',extension_outputs={f:sha(run/f) for f in ['metrics.csv','topk.csv','train_edited.csv']});save_json(manifest_path,d)
            shutil.copyfile(result,RESULT/(name+'.metrics.csv'));shutil.copyfile(manifest_path,RESULT/(name+'.manifest.json'))
            print('COMPLETED',name,flush=True)
        status['state']='completed';save_json(state_path,status)
if __name__=='__main__':main()
