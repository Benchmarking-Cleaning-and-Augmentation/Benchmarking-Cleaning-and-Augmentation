"""Finish random_add LightGCN exactly as run_experiments.py would, after its queue parent was stopped
to keep SASRec off this machine. Waits for the training PID, then runs the same evaluate.py command."""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path('/home/user/Benchmarking-Cleaning-and-Augmentation')
BASE = ROOT/'runs/baby_products'; DATA = ROOT/'data/amazon_baby_products'; CODE = BASE/'code/method_coserec'
PY = str(ROOT/'.venv/bin/python'); PID = int(sys.argv[1]); name = 'random_add-5pct-LightGCN-s1'
run = BASE/'runs'/name; result = BASE/'results'/(name+'.csv'); log = BASE/'logs'/(name+'.log'); STATE = BASE/'training-status.json'
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', MPLCONFIGDIR='/workspace/.cache/matplotlib')
while os.path.exists(f'/proc/{PID}'): time.sleep(30)
trained = (run/'topk.csv').exists() and 'best validation NDCG@20' in log.read_text(errors='replace')
rc = 1
if trained:
    with log.open('a') as f:
        rc = subprocess.run([PY, str(CODE/'src/evaluate.py'), '--data', str(DATA), '--run', str(run), '--results', str(result), '--ks', '10', '20', '50'],
                            cwd=CODE, env=ENV, stdout=f, stderr=subprocess.STDOUT).returncode
status = json.loads(STATE.read_text())
status['runs'][name].update(state='completed' if rc == 0 else 'failed', exit_code=rc, finished=time.time(),
                            note='queue parent stopped before SASRec; evaluate.py run by finisher with identical arguments' + ('' if trained else '; training did not produce topk.csv'))
status['runs'].pop('random_add-5pct-SASRec-s1', None)
status.update(planned_training_runs=2, selected_backbones=['BPR', 'LightGCN'], sasrec_moved_to_session='I')
tmp = STATE.with_suffix('.tmp'); tmp.write_text(json.dumps(status, indent=2)+'\n'); tmp.replace(STATE)
with (BASE/'queue-C.log').open('a') as q: q.write(f"{'COMPLETED' if rc == 0 else 'FAILED'} {name}\nQUEUE FINISHED (SASRec moved to session I)\n")
