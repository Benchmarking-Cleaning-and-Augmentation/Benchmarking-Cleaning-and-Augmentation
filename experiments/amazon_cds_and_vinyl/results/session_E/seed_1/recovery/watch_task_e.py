"""Keep resource evidence and finalize downloadable artifacts after the queue exits."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import time

B = Path(__file__).resolve().parent

def process_state(pid):
    try:
        text = Path(f'/proc/{pid}/status').read_text()
        return {k: re.search(rf'^{k}:\s*(.*)$', text, re.M).group(1)
                for k in ['Name', 'State', 'VmRSS', 'Threads']}
    except (FileNotFoundError, AttributeError):
        return None

def read_status():
    return json.loads((B / 'training-status.json').read_text())

def snapshot():
    status = read_status()
    current = {'observed_at_unix': time.time(), 'runner_pid': status['runner_pid'],
               'runner': process_state(status['runner_pid']), 'runs': {}}
    for model, entry in status['runs'].items():
        log = B / 'logs' / f'{model}.log'
        lines = log.read_text(errors='replace').splitlines() if log.exists() else []
        progress = [line for line in lines if 'INFO' in line or 'Error' in line or 'restored the best' in line]
        current['runs'][model] = {'state': entry['state'], 'process': process_state(entry.get('pid', -1)),
                                 'recent_progress': progress[-5:]}
    for key in ['memory.current', 'memory.events', 'cpu.stat']:
        path = Path('/sys/fs/cgroup') / key
        current[key] = path.read_text() if path.exists() else None
    (B / 'progress.json').write_text(json.dumps(current, indent=2)+'\n')
    with (B / 'logs/resources.jsonl').open('a') as f:
        f.write(json.dumps(current)+'\n')
    return current, status

def finalize():
    spec = importlib.util.spec_from_file_location('task_e', B / 'run_task_e.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.package()
    delivery = B / 'delivery'
    for file in ['progress.json', 'watch_task_e.py']:
        shutil.copy2(B / file, delivery / file)
    shutil.copy2(B / 'logs/resources.jsonl', delivery / 'resources.jsonl')
    shutil.copy2(B / 'logs/queue.log', delivery / 'queue.log')
    for name in ['restart-report.json', 'restart_lightgcn.py', 'interruption-report.json']:
        if (B / name).exists(): shutil.copy2(B / name, delivery / name)
    attempts = B / 'attempts'
    if attempts.exists():
        for attempt in attempts.iterdir():
            dest = delivery / 'attempts' / attempt.name
            dest.mkdir(parents=True, exist_ok=True)
            for name in ['LightGCN.log', 'training-status.json', 'interruption-report.json']:
                if (attempt / name).exists(): shutil.copy2(attempt / name, dest / name)
    code = delivery / 'code'
    code.mkdir(exist_ok=True)
    for name in ['inputs_method-coserec_code_only', 'inputs_youngmin_protocol_only']:
        shutil.copytree(B / name, code / name, dirs_exist_ok=True)
    source = next(B.glob('inputs_Benchmarking*/Benchmarking*/src/interventions'))
    yeji = code / 'yeji_interventions'
    yeji.mkdir(exist_ok=True)
    for name in ['uniform_prune.py', 'contract.py']:
        shutil.copy2(source / name, yeji / name)
    status = read_status()
    checks = {}
    for model, entry in status['runs'].items():
        files = ['test.csv', 'manifest.json', 'topk.csv.gz', 'train_edited.sha256', f'{model}.log', f'{model}-evaluate.log']
        checks[model] = {'state': entry['state'], 'files_present': {f: (delivery / model / f).exists() for f in files}}
    checks['all_completed_and_required_outputs_present'] = all(
        e['state'] == 'completed' and all(e['files_present'].values()) for e in list(checks.values()))
    (delivery / 'delivery-checks.json').write_text(json.dumps(checks, indent=2)+'\n')
    lines = []
    for file in sorted(delivery.rglob('*')):
        if file.is_file() and file.name != 'SHA256SUMS':
            lines.append(hashlib.sha256(file.read_bytes()).hexdigest()+'  '+str(file.relative_to(delivery)))
    (delivery / 'SHA256SUMS').write_text('\n'.join(lines)+'\n')
    tmp = B / 'task_E_artifacts.finalizing.tar.gz'
    with tarfile.open(tmp, 'w:gz') as tar:
        tar.add(delivery, arcname='task_E')
    tmp.replace(B / 'task_E_artifacts.tar.gz')
    print(json.dumps(checks), flush=True)

while True:
    current, status = snapshot()
    runner = current['runner']
    if not runner or runner.get('State', '').startswith('Z'):
        if not status.get('finished_at'):
            status['state'] = 'interrupted_or_runner_failed'
            status['runner_missing_observed_at_unix'] = time.time()
            for model, entry in status['runs'].items():
                if entry['state'] != 'completed':
                    entry['state'] = 'child_still_running_without_queue' if process_state(entry.get('pid', -1)) else 'interrupted_or_not_started'
            (B / 'training-status.json').write_text(json.dumps(status, indent=2)+'\n')
        finalize()
        import subprocess
        organizer = B / 'organize_session_e.py'
        if organizer.exists():
            subprocess.run([str(B / 'venv/bin/python'), str(organizer)], check=True)
        break
    time.sleep(60)
