"""Continue task E and keep BPR and both interrupted attempts intact."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import run_task_e as q

B = Path(__file__).resolve().parent

def main():
    lock = (B / 'lightgcn-run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    q.status = json.loads(q.STATE.read_text())
    assert q.status['runs']['BPR']['state'] == 'completed'
    previous = q.status['runs']['LightGCN']
    assert not Path(f"/proc/{previous['pid']}").exists(), 'Previous process still exists'
    provenance = json.loads((B / 'provenance.json').read_text())
    for relative, sha in provenance['source_files'].items():
        assert hashlib.sha256((B / relative).read_bytes()).hexdigest() == sha, relative
    for name, info in json.loads((B / 'data-audit.json').read_text()).items():
        assert hashlib.sha256((q.DATA / name).read_bytes()).hexdigest() == info['sha256'], name
    assert hashlib.sha256((q.SOURCE / 'train_edited.csv').read_bytes()).hexdigest() == provenance['train_edited_sha256']
    archive = B / 'attempts/LightGCN-attempt2-interrupted'
    archive.mkdir(parents=True, exist_ok=False)
    shutil.copy2(q.STATE, archive / 'training-status-before-observation.json')
    previous.update(state='interrupted', interruption_observed_at=q.now(),
                    last_logged_training_epoch_zero_based=23,
                    last_logged_validation_epoch_zero_based=19,
                    last_logged_valid_ndcg_at_20=0.0218,
                    reason='Runner, trainer and watcher processes absent; saved heartbeat stale. Exact stop time/cause unknown.')
    q.status.setdefault('attempt_history', []).append(previous.copy())
    run = B / 'runs/uniform_prune-5pct-LightGCN-s1'
    shutil.move(str(run), archive / 'run')
    shutil.move(str(B / 'logs/LightGCN.log'), archive / 'LightGCN.log')
    run.mkdir()
    os.link(q.SOURCE / 'train_edited.csv', run / 'train_edited.csv')
    for name in ['manifest.json','train_edited.sha256']: shutil.copy2(q.SOURCE / name, run / name)
    source = next((B / 'attempts/LightGCN-attempt1-interrupted/run/recbole_ckpt').glob('*.pth'))
    report = {'started_at': q.now(), 'attempt': 3, 'resume_checkpoint': str(source),
              'resume_checkpoint_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'source_epoch_zero_based': 24, 'start_epoch_zero_based': 25,
              'source_attempt': 1, 'reason_for_selection': 'Furthest verified compatible checkpoint across interrupted attempts.',
              'fixed_source_modified': False, 'recovery_adapter': str(B / 'resume_backbone.py'),
              'training_hyperparameters_changed': False,
              'legacy_rng_missing': True, 'future_epoch_recovery_saves_rng': True,
              'limitation': 'Legacy checkpoint lacks RNG state; resumed stochastic sequence differs from uninterrupted training.'}
    (B / 'resume-report.json').write_text(json.dumps(report, indent=2)+'\n')
    manifest = json.loads((run / 'manifest.json').read_text())
    manifest.update(attempt=3, resume=report)
    (run / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    entry = {'state':'pending', 'attempt':3, 'started_at':q.now(), 'run_dir':str(run),
             'log':str(B / 'logs/LightGCN.log'), 'resume_report':str(B / 'resume-report.json')}
    q.status['runs']['LightGCN'] = entry
    q.status.update(runner_pid=os.getpid(), state='running',
                    completion_counts={'completed':1,'running':1,'interrupted_attempts':2})
    q.status.pop('finished_at',None)
    q.save()
    for sig in [signal.SIGTERM,signal.SIGINT]: signal.signal(sig,q.stop)
    q.ENV.update(TASK_E_RESUME_CHECKPOINT=str(source))
    cmd = [sys.executable,str(B / 'resume_backbone.py'),'--data',str(q.DATA),'--run',str(run),
           '--backbone','LightGCN','--config',str(q.CODE / 'config/lightgcn.yaml'),
           '--seed','1','--device','cpu','--epochs','300','--eval_step','5','--stopping_step','4','--topk','50']
    print(q.now(),'RESUME LightGCN epoch=25 attempt=3',flush=True)
    rc = q.execute(cmd,B / 'logs/LightGCN.log',entry,'training_and_export')
    entry['training_exit_code'] = rc
    if rc == 0 and not q.interrupted:
        result = B / 'results/uniform_prune-5pct-LightGCN-s1.csv'
        cmd = [sys.executable,str(q.CODE / 'src/evaluate.py'),'--data',str(q.DATA),'--run',str(run),'--results',str(result),'--ks','10','20','50']
        rc = q.execute(cmd,B / 'logs/LightGCN-evaluate.log',entry,'test_evaluation')
        entry['evaluation_exit_code'] = rc
        entry['state'] = 'completed' if rc==0 and result.exists() and (run / 'topk.csv').exists() else 'failed_evaluation'
        if entry['state']=='completed': entry['test_csv']=str(result)
    else: entry['state']='interrupted' if q.interrupted else 'failed_training_or_export'
    entry['finished_at']=q.now()
    q.status['finished_at']=q.now()
    q.status['state']='completed' if entry['state']=='completed' else 'incomplete'
    q.status['completion_counts']={'completed':sum(v['state']=='completed' for v in q.status['runs'].values()),'interrupted_attempts':2}
    q.save()
    q.package()
    if (B / 'organize_session_e.py').exists():
        subprocess.run([sys.executable,str(B / 'organize_session_e.py')],cwd=B,env=q.ENV,check=True)
    print(q.now(),'LightGCN',entry['state'],flush=True)

if __name__=='__main__': main()
