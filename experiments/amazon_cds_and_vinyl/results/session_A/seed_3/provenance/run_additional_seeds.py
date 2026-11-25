"""Only baseline BPR/LightGCN seeds 2 and 3, serial CPU execution."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'additional_seeds'
DATA=ROOT/'data/amazon_cds_and_vinyl'
CODE=ROOT/'code/method-coserec_code_only/method_coserec'
YUNJI=ROOT/'code/yunji_code_only/yunji'
STATE=BASE/'training-status.json'
PY=sys.executable
ENV=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',MPLCONFIGDIR=str(BASE/'mplcache'))

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4194304),b''):h.update(block)
    return h.hexdigest()

def save():
    state['updated_at_unix']=time.time()
    state['counts']={k:sum(e['state']==k for e in state['runs'].values()) for k in sorted({e['state'] for e in state['runs'].values()})}
    temporary=STATE.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2,ensure_ascii=False)+'\n');temporary.replace(STATE)

def command(args,log,env=ENV):
    with log.open('a') as output:
        output.write('\nCOMMAND '+json.dumps(args)+'\n');output.flush()
        return subprocess.run(args,cwd=BASE,env=env,stdout=output,stderr=subprocess.STDOUT).returncode

def organize():
    rc=command([PY,str(ROOT/'organize_additional_seeds.py')],BASE/'logs/organizer.log')
    if rc:print(f'WARNING: packaging failed ({rc}); see organizer.log',flush=True)

BASE.mkdir(exist_ok=True)
lock=(BASE/'queue.lock').open('a')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:raise SystemExit('A seed 2/3 queue is already active; no duplicate launched.')
for name in ['logs','runs','results','interventions','provenance']:(BASE/name).mkdir(exist_ok=True)
original=json.loads((ROOT/'execution/manifest.json').read_text())
assert original['counts']['completed']==2
if STATE.exists():
    state=json.loads(STATE.read_text())
else:
    state={'assignment':'A','dataset':'CDs & Vinyl','method':'baseline','additional_seeds':[2,3],
           'device':'cpu','settings':original['settings'],'source_commit_claims':original['source_commit_claims'],
           'source_verification':original['source_verification'],'data_files':original['data_files'],
           'train_rows':1305012,'reference_five_percent_budget':65251,'requested_edits':0,'actual_edits':0,
           'planned_new_runs':4,'reused_runs':0,'started_at_unix':time.time(),'runs':{}}
    for seed in [2,3]:
        for model in ['BPR','LightGCN']:
            state['runs'][f'baseline-0-{model}-s{seed}']={'backbone':model,'seed':seed,'state':'pending','attempts':[]}
state.update(state='preflight',queue_pid=os.getpid());save()
try:
    assert all(sha(DATA/name)==v['sha256'] for name,v in state['data_files'].items())
    expected=json.loads((ROOT/'execution/provenance/source_sha256.json').read_text())
    assert all(sha(ROOT/'code'/name)==v for name,v in expected.items())
    shutil.copyfile(ROOT/'execution/provenance/source_sha256.json',BASE/'provenance/source_sha256.json')
    for name in ['backbone_recovery_entry.py','run_additional_seeds.py']:
        shutil.copyfile(ROOT/name,BASE/'provenance'/name)
    with (BASE/'provenance/pip_freeze.txt').open('w') as output:subprocess.run([PY,'-m','pip','freeze'],stdout=output,check=True)
    # Run the specified intervention once per seed and share across backbones.
    for seed in [2,3]:
        intervention=BASE/'interventions'/f'baseline-s{seed}'
        if not (intervention/'manifest.json').exists():
            cmd=[PY,str(YUNJI/'src/intervene.py'),'--data',str(DATA),'--out',str(intervention),'--method','baseline','--seed',str(seed)]
            rc=command(cmd,BASE/'logs'/f'intervene-baseline-s{seed}.log')
            if rc:raise RuntimeError(f'Intervention seed {seed} exited {rc}')
        mf=json.loads((intervention/'manifest.json').read_text())
        assert mf['seed']==seed and mf['n_edits_actual']==mf['budget_requested']==0
        assert mf['n_train_before']==mf['n_train_after']==1305012
        assert sha(intervention/'train_edited.csv')==state['data_files']['train.csv']['sha256']
        for model in ['BPR','LightGCN']:
            name=f'baseline-0-{model}-s{seed}';run=BASE/'runs'/name;run.mkdir(exist_ok=True)
            if not (run/'train_edited.csv').exists():os.link(intervention/'train_edited.csv',run/'train_edited.csv')
            if not (run/'manifest.json').exists():shutil.copyfile(intervention/'manifest.json',run/'manifest.json')
            state['runs'][name]['train_edited_sha256']=sha(run/'train_edited.csv')
    state['state']='running';save();organize()
    print('PLANNED: baseline BPR s2 -> baseline LightGCN s2 -> baseline BPR s3 -> baseline LightGCN s3; new=4, reused=0',flush=True)
    for name,entry in state['runs'].items():
        model=entry['backbone'];seed=entry['seed'];run=BASE/'runs'/name;result=BASE/'results'/f'{name}.csv'
        if entry['state']=='completed' and result.exists() and (run/'topk.csv').exists():continue
        attempt_number=len(entry['attempts'])+1
        training=[PY,str(ROOT/'backbone_recovery_entry.py'),'--data',str(DATA),'--run',str(run),'--backbone',model,'--seed',str(seed),'--topk','50','--config',str(CODE/'config'/f'{model.lower()}.yaml'),'--device','cpu','--epochs','300','--eval_step','5','--stopping_step','4']
        evaluation=[PY,str(CODE/'src/evaluate.py'),'--data',str(DATA),'--run',str(run),'--results',str(result),'--ks','10','20','50']
        env=dict(ENV)
        recovery=run/'recbole_ckpt/recovery_latest.pth'
        if recovery.exists():
            immutable=run/f'recovery-input-attempt{attempt_number}.pth';shutil.copy2(recovery,immutable)
            env['CDS_MULTISEED_RECOVERY']=str(immutable)
        log=BASE/'logs'/f'{name}-attempt{attempt_number}.log'
        attempt={'number':attempt_number,'started_at_unix':time.time(),'training_command':training,'evaluation_command':evaluation,'log':str(log),'recovery_input':env.get('CDS_MULTISEED_RECOVERY')}
        entry['attempts'].append(attempt);entry.setdefault('started_at_unix',time.time());entry['state']='training';save()
        print('START',name,'attempt',attempt_number,flush=True)
        rc=command(training,log,env);attempt['training_exit_code']=rc
        if rc:
            entry.update(state='failed_training',finished_at_unix=time.time());save();organize();continue
        entry['state']='evaluating';save()
        rc=command(evaluation,BASE/'logs'/f'{name}-evaluation.log');attempt['evaluation_exit_code']=rc
        if rc:
            entry.update(state='failed_evaluation',finished_at_unix=time.time());save();organize();continue
        mf=json.loads((run/'manifest.json').read_text())
        assert mf['backbone_seed']==seed and mf['epochs_configured']==300 and mf['eval_step']==5 and mf['stopping_step']==4
        assert mf['topk_exported']==50 and mf['n_edits_actual']==0
        assert all(sha(DATA/f)==v['sha256'] for f,v in state['data_files'].items())
        mf.update(evaluation_status='completed',device='cpu',final_test_ks=[10,20,50],train_edited_sha256=entry['train_edited_sha256'],recovery_state_captured_from_first_validation=True,source_commit_claim=state['source_commit_claims']['method/coserec'])
        (run/'manifest.json').write_text(json.dumps(mf,indent=2)+'\n')
        entry.update(state='completed',finished_at_unix=time.time(),final_test_csv=str(result),topk_csv=str(run/'topk.csv'),manifest=str(run/'manifest.json'))
        save();organize();print('COMPLETED',name,flush=True)
    state['state']='completed' if all(e['state']=='completed' for e in state['runs'].values()) else 'finished_with_failures'
except BaseException as error:
    state.update(state='failed',error=str(error),traceback=traceback.format_exc());traceback.print_exc()
finally:
    save();organize();print('QUEUE',state['state'],flush=True)
