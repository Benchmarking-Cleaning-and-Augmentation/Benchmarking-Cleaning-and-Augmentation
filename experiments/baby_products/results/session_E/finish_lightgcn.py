"""Finish uniform_prune-5pct-LightGCN-s1 after its queue parent was stopped (SASRec moved to shard G).

Waits for the orphaned training PID, then runs the same evaluate.py step the queue would have run
and records the result in training-status.json exactly like run_experiments.py does.
"""
import json, os, subprocess, sys, time
from pathlib import Path

PID = int(sys.argv[1])
ROOT = Path('/home/user/Benchmarking-Cleaning-and-Augmentation')
BASE = ROOT/'runs/baby_products'
DATA = ROOT/'data/amazon_baby_products'
CODE = BASE/'code/method_coserec'
PY = str(ROOT/'.venv/bin/python')
NAME = 'uniform_prune-5pct-LightGCN-s1'
RUN, RESULT, LOG = BASE/'runs'/NAME, BASE/'results'/(NAME+'.csv'), BASE/'logs'/(NAME+'.log')
STATE = BASE/'training-status.json'
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
           MKL_NUM_THREADS='4', MPLCONFIGDIR='/workspace/.cache/matplotlib')


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def save(status):
    tmp = STATE.with_suffix('.tmp'); tmp.write_text(json.dumps(status, indent=2)+'\n'); tmp.replace(STATE)


while alive(PID):
    time.sleep(30)

status = json.loads(STATE.read_text())
status.update(shard='E', planned_training_runs=2, selected_methods=['uniform_prune'],
              selected_backbones=['BPR', 'LightGCN'])
entry = status['runs'].setdefault(NAME, {})
log_text = LOG.read_text(errors='replace')
started = entry.get('started', 0)
trained = (RUN/'topk.csv').exists() and (RUN/'topk.csv').stat().st_mtime > started and 'top-50 lists for' in log_text
if trained:
    with LOG.open('a') as f:
        p = subprocess.run([PY, str(CODE/'src/evaluate.py'), '--data', str(DATA), '--run', str(RUN),
                            '--results', str(RESULT), '--ks', '10', '20', '50'],
                           cwd=CODE, env=ENV, stdout=f, stderr=subprocess.STDOUT)
    code = p.returncode
else:
    code = 1
entry.update(state='completed' if code == 0 else 'failed', exit_code=code, finished=time.time(),
             note='queue parent stopped before SASRec (moved to shard G); training finished as orphan, '
                  'evaluation run by finish_lightgcn.py' + ('' if trained else '; training did not produce topk.csv'))
save(status)
print(entry['state'].upper(), NAME, flush=True)
