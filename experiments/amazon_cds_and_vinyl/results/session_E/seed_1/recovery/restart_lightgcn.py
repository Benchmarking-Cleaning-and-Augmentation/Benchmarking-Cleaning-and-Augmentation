"""Restart the interrupted LightGCN with the unchanged fixed entry points."""
import fcntl
import hashlib
import json
import os
import shutil
import signal
import sys
from pathlib import Path

import run_task_e as q

B = Path(__file__).resolve().parent

def main():
    lock = (B / 'lightgcn-run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    q.status = json.loads(q.STATE.read_text())
    assert q.status['runs']['BPR']['state'] == 'completed'
    assert q.status['runs']['LightGCN']['state'] == 'interrupted'
    provenance = json.loads((B / 'provenance.json').read_text())
    for relative, digest in provenance['source_files'].items():
        assert hashlib.sha256((B / relative).read_bytes()).hexdigest() == digest, relative
    audit = json.loads((B / 'data-audit.json').read_text())
    for name, info in audit.items():
        assert hashlib.sha256((q.DATA / name).read_bytes()).hexdigest() == info['sha256'], name
    assert hashlib.sha256((q.SOURCE / 'train_edited.csv').read_bytes()).hexdigest() == provenance['train_edited_sha256']
    history = B / 'attempts/LightGCN-attempt1-interrupted'
    history.mkdir(parents=True, exist_ok=False)
    shutil.copy2(q.STATE, history / 'training-status.json')
    shutil.copy2(B / 'interruption-report.json', history / 'interruption-report.json')
    run = B / 'runs/uniform_prune-5pct-LightGCN-s1'
    shutil.move(str(run), history / 'run')
    shutil.move(str(B / 'logs/LightGCN.log'), history / 'LightGCN.log')
    run.mkdir()
    os.link(q.SOURCE / 'train_edited.csv', run / 'train_edited.csv')
    for name in ['manifest.json', 'train_edited.sha256']:
        shutil.copy2(q.SOURCE / name, run / name)
    manifest = json.loads((run / 'manifest.json').read_text())
    manifest.update(attempt=2, restart_from_epoch_zero=True,
                    restart_reason='Fixed run_backbone.py has no training-resume flag; attached protocol specifies fresh restart for incomplete training.',
                    previous_attempt=str(history), previous_attempt_completed=False)
    (run / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    report = {'started_at': q.now(), 'selected_backbones': ['LightGCN'],
              'completed_BPR_preserved': True, 'new_training_attempts': 1,
              'resume_from_checkpoint': False, 'restart_from_epoch_zero': True,
              'data_regenerated': False, 'fixed_source_hashes_verified': True,
              'original_data_hashes_verified': True,
              'train_edited_sha256': provenance['train_edited_sha256'],
              'previous_attempt': str(history), 'settings_changed': False,
              'reason': manifest['restart_reason']}
    (B / 'restart-report.json').write_text(json.dumps(report, indent=2)+'\n')
    q.status.setdefault('attempt_history', []).append(json.loads((history / 'training-status.json').read_text())['runs']['LightGCN'])
    entry = {'state': 'pending', 'attempt': 2, 'started_at': q.now(),
             'run_dir': str(run), 'log': str(B / 'logs/LightGCN.log'),
             'restart_report': str(B / 'restart-report.json')}
    q.status['runs']['LightGCN'] = entry
    q.status.update(runner_pid=os.getpid(), state='running', restart_attempted=True,
                    completion_counts={'completed': 1, 'running': 1, 'interrupted_attempts': 1})
    q.status.pop('finished_at', None)
    q.save()
    for sig in [signal.SIGTERM, signal.SIGINT]: signal.signal(sig, q.stop)
    print(q.now(), 'RESTART LightGCN attempt=2 epoch=0 BPR preserved', flush=True)
    cmd = [sys.executable, str(q.CODE / 'src/run_backbone.py'), '--data', str(q.DATA),
           '--run', str(run), '--backbone', 'LightGCN', '--config', str(q.CODE / 'config/lightgcn.yaml'),
           '--seed', '1', '--device', 'cpu', '--epochs', '300', '--eval_step', '5',
           '--stopping_step', '4', '--topk', '50']
    rc = q.execute(cmd, B / 'logs/LightGCN.log', entry, 'training_and_export')
    entry['training_exit_code'] = rc
    if rc == 0 and not q.interrupted:
        result = B / 'results/uniform_prune-5pct-LightGCN-s1.csv'
        cmd = [sys.executable, str(q.CODE / 'src/evaluate.py'), '--data', str(q.DATA),
               '--run', str(run), '--results', str(result), '--ks', '10', '20', '50']
        rc = q.execute(cmd, B / 'logs/LightGCN-evaluate.log', entry, 'test_evaluation')
        entry['evaluation_exit_code'] = rc
        entry['state'] = 'completed' if rc == 0 and result.exists() and (run / 'topk.csv').exists() else 'failed_evaluation'
        if entry['state'] == 'completed': entry['test_csv'] = str(result)
    else:
        entry['state'] = 'interrupted' if q.interrupted else 'failed_training_or_export'
    entry['finished_at'] = q.now()
    q.status['state'] = 'completed' if entry['state'] == 'completed' else 'incomplete'
    q.status['finished_at'] = q.now()
    q.status['completion_counts'] = {'completed': sum(e['state'] == 'completed' for e in q.status['runs'].values()),
                                     'interrupted_attempts': 1}
    q.save()
    q.package()
    print(q.now(), 'LightGCN', entry['state'], flush=True)

if __name__ == '__main__':
    main()
