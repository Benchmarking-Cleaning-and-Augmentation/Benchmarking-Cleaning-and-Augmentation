"""Run only assigned task E, sequentially, preserving the attached model code."""
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import time

BASE = Path(__file__).resolve().parent
CODE = BASE / 'inputs_method-coserec_code_only/method_coserec'
DATA = BASE / 'inputs_CDs_and_Vinyl_benchmark_data/amazon_cds_and_vinyl'
SOURCE = BASE / 'interventions/uniform_prune-s1'
STATE = BASE / 'training-status.json'
ENV = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
           OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
           MPLCONFIGDIR=str(BASE / '.cache/matplotlib'))
status = {'task': 'E', 'method': 'uniform_prune', 'planned_new_runs': 2,
          'reused_runs': 0, 'device': 'cpu', 'seed': 1, 'epochs_max': 300,
          'eval_step': 5, 'stopping_step': 4, 'valid_metric': 'NDCG@20',
          'topk': 50, 'ks': [10, 20, 50], 'runner_pid': os.getpid(),
          'runs': {m: {'state': 'pending'} for m in ['BPR', 'LightGCN']}}
child = None
interrupted = False

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def save():
    status['updated_at'] = now()
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(status, indent=2) + '\n')
    tmp.replace(STATE)

def stop(signum, frame):
    global interrupted
    interrupted = True
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGTERM)

def execute(cmd, log, entry, stage):
    global child
    entry.update(state=stage, command=cmd, stage_started_at=now())
    save()
    with log.open('a') as handle:
        handle.write('\n' + now() + '\n' + json.dumps(cmd) + '\n')
        handle.flush()
        child = subprocess.Popen(cmd, cwd=CODE, env=ENV, stdout=handle,
                                 stderr=subprocess.STDOUT)
        entry['pid'] = child.pid
        save()
        while child.poll() is None:
            entry['heartbeat_at'] = now()
            save()
            time.sleep(10)
        rc = child.returncode
        child = None
        handle.write(f'\n{now()} stage={stage} exit_code={rc}\n')
        return rc

def package():
    out = BASE / 'delivery'
    out.mkdir(exist_ok=True)
    for name in ['training-status.json', 'provenance.json', 'data-audit.json']:
        shutil.copy2(BASE / name, out / name)
    for model in ['BPR', 'LightGCN']:
        run = BASE / 'runs' / f'uniform_prune-5pct-{model}-s1'
        dest = out / model
        dest.mkdir(exist_ok=True)
        for name in ['manifest.json', 'train_edited.sha256']:
            if (run / name).exists(): shutil.copy2(run / name, dest / name)
        result = BASE / 'results' / f'uniform_prune-5pct-{model}-s1.csv'
        if result.exists(): shutil.copy2(result, dest / 'test.csv')
        for suffix in ['.log', '-evaluate.log']:
            log = BASE / 'logs' / f'{model}{suffix}'
            if log.exists(): shutil.copy2(log, dest / log.name)
        topk = run / 'topk.csv'
        if topk.exists() and not (dest / 'topk.csv.gz').exists():
            with topk.open('rb') as source, gzip.open(dest / 'topk.csv.gz', 'wb') as target:
                shutil.copyfileobj(source, target)
    shutil.copy2(BASE / 'logs/intervene-uniform_prune.log', out)
    shutil.copy2(SOURCE / 'manifest.json', out / 'intervention-manifest.json')
    shutil.copy2(SOURCE / 'train_edited.sha256', out)
    edited_archive = out / 'train_edited.csv.gz'
    if not edited_archive.exists():
        with (SOURCE / 'train_edited.csv').open('rb') as source, gzip.open(edited_archive, 'wb') as target:
            shutil.copyfileobj(source, target)
    for name in ['run_task_e.py', 'install-torch.log', 'install-recbole.log', 'install-runtime.log', 'environment-freeze.txt', 'resolved-configs.json']:
        if (BASE / name).exists(): shutil.copy2(BASE / name, out / name)
    audit = json.loads((BASE / 'data-audit.json').read_text())
    unchanged = all(hashlib.sha256((DATA / name).read_bytes()).hexdigest() == info['sha256'] for name, info in audit.items())
    (out / 'integrity.json').write_text(json.dumps({'original_data_unchanged': unchanged, 'generated_at': now()}, indent=2)+'\n')
    with tarfile.open(BASE / 'task_E_artifacts.tar.gz', 'w:gz') as tar:
        tar.add(out, arcname='task_E')

def main():
    for s in [signal.SIGTERM, signal.SIGINT]: signal.signal(s, stop)
    status['started_at'] = now()
    save()
    print('Assigned: uniform_prune x BPR, LightGCN; new=2 reused=0', flush=True)
    for model in ['BPR', 'LightGCN']:
        entry = status['runs'][model]
        if interrupted:
            entry.update(state='not_started_due_to_interruption')
            continue
        run = BASE / 'runs' / f'uniform_prune-5pct-{model}-s1'
        run.mkdir(parents=True, exist_ok=True)
        os.link(SOURCE / 'train_edited.csv', run / 'train_edited.csv')
        shutil.copy2(SOURCE / 'manifest.json', run / 'manifest.json')
        shutil.copy2(SOURCE / 'train_edited.sha256', run / 'train_edited.sha256')
        log = BASE / 'logs' / f'{model}.log'
        entry.update(started_at=now(), run_dir=str(run), log=str(log))
        cmd = [sys.executable, str(CODE / 'src/run_backbone.py'), '--data', str(DATA),
               '--run', str(run), '--backbone', model, '--config', str(CODE / 'config' / f'{model.lower()}.yaml'),
               '--seed', '1', '--device', 'cpu', '--epochs', '300', '--eval_step', '5',
               '--stopping_step', '4', '--topk', '50']
        print(now(), 'START', model, flush=True)
        rc = execute(cmd, log, entry, 'training_and_export')
        entry['training_exit_code'] = rc
        if rc == 0 and not interrupted:
            result = BASE / 'results' / f'uniform_prune-5pct-{model}-s1.csv'
            cmd = [sys.executable, str(CODE / 'src/evaluate.py'), '--data', str(DATA),
                   '--run', str(run), '--results', str(result), '--ks', '10', '20', '50']
            rc = execute(cmd, BASE / 'logs' / f'{model}-evaluate.log', entry, 'test_evaluation')
            entry['evaluation_exit_code'] = rc
            if rc == 0 and result.exists() and (run / 'topk.csv').exists():
                entry.update(state='completed', test_csv=str(result))
            else:
                entry.update(state='interrupted' if interrupted else 'failed_evaluation')
        else:
            entry.update(state='interrupted' if interrupted else 'failed_training_or_export')
        entry['finished_at'] = now()
        save()
        print(now(), model, entry['state'], flush=True)
        package()
    status['finished_at'] = now()
    status['state'] = 'completed' if all(x['state'] == 'completed' for x in status['runs'].values()) else 'incomplete'
    save()
    package()
    print(now(), status['state'], flush=True)

if __name__ == '__main__':
    main()
