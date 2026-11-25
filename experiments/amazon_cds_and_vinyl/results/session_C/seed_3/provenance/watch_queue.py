"""Local interruption recording. External notifications require a separate automation."""
import datetime as dt
import fcntl
import json
from pathlib import Path
import subprocess
import time

BASE=Path(__file__).resolve().parent

def alive(pid,suffix):
    if not pid:return False
    try:args=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
    except OSError:return False
    return any(a.endswith(suffix) for a in args)

def main():
    lock=(BASE/'.watch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        p=BASE/'training-status.json';state=json.loads(p.read_text())
        if alive(state.get('supervisor_pid'),b'/run_additional_seeds.py'):
            time.sleep(30);continue
        if state['queue_state'] in ('completed','failed','interrupted'):return
        workers=[e for e in state['runs'].values() if e['state'] in ('training','evaluating') and alive(e.get('pid'),(b'/backbone_entry.py',b'/evaluate.py'))]
        if workers:
            # Preserve an orphaned live trainer; do not start a duplicate or mark it interrupted.
            time.sleep(30);continue
        now=dt.datetime.now(dt.timezone.utc).isoformat()
        for e in state['runs'].values():
            if e['state'] in ('training','evaluating'):
                e.update(state='interrupted',detected_at_utc=now,reason='Supervisor and actual training/evaluation process are absent; cause is unknown.')
        state.update(queue_state='interrupted',updated_at_utc=now)
        tmp=p.with_suffix('.watch.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(p)
        (BASE/'interruption-alert.json').write_text(json.dumps({'at_utc':now,'state':'interrupted','external_notification_available':False},indent=2)+'\n')
        subprocess.call(['/workspace/venvs/recsys/bin/python',str(BASE/'package_results.py')]);return

if __name__=='__main__':main()
