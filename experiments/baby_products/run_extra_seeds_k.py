"""Extra-seed Baby Products runs for task K (random_drop x SASRec) with the seed-1 settings unchanged.

Copy of run_extra_seeds.py that also accepts random_drop and SASRec; the shared script is left untouched.
SASRec needs the session G sequences.py fix (users whose whole train history was dropped): see
experiments/baby_products/results/session_K/code-change/. Seed 1 sequences are identical with and without it.

run_experiments.py hard-codes seed 1 and is left untouched so the finished seed-1 results are
preserved. This script reuses the same frozen code, config and arguments and changes only the seed
(intervention draw + model init/sampling) and the output names (-s2, -s3). Resumable and sequential;
one queue per machine (flock). With --wait-for it first waits for another queue's process to exit so
two trainings never share the CPU.
"""
import argparse, fcntl, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get('BABY_EXPERIMENT_DIR', str(ROOT/'runs/baby_products'))).resolve()
DATA = ROOT/'data/amazon_baby_products'
PY = sys.executable
CODE = BASE/'code/method_coserec'
INTERVENE = BASE/'code/yunji/src/intervene.py'   # same source seed-1 random_add came from
STATE = BASE/'training-status-seeds.json'
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
           MKL_NUM_THREADS='4', MPLCONFIGDIR=str(BASE/'.cache/matplotlib'))


def save(status):
    tmp = STATE.with_suffix('.tmp'); tmp.write_text(json.dumps(status, indent=2)+'\n'); tmp.replace(STATE)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds', nargs='+', type=int, required=True)
    ap.add_argument('--method', default='random_add', choices=['random_add', 'random_drop'])
    ap.add_argument('--backbones', nargs='+', default=['SASRec'], choices=['BPR', 'LightGCN', 'SASRec'])
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--wait-for', default=None, help='pgrep -f pattern; wait until no such process remains')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    if 1 in a.seeds:
        sys.exit('seed 1 is the finished main run; refusing to overwrite it')
    plan = [(s, m) for s in a.seeds for m in a.backbones]
    if a.dry_run:
        for s, m in plan: print(a.method, m, f'seed={s} budget=5% device={a.device}')
        return
    BASE.mkdir(parents=True, exist_ok=True); (BASE/'logs').mkdir(exist_ok=True); (BASE/'.cache/matplotlib').mkdir(parents=True, exist_ok=True)
    lock = open(BASE/'.extra-seeds.lock', 'w')
    try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: sys.exit('another extra-seed queue holds the lock on this machine')
    if a.wait_for:
        print('WAITING for', a.wait_for, flush=True)
        while subprocess.run(['pgrep', '-f', a.wait_for], capture_output=True).returncode == 0: time.sleep(60)
        print('WAIT DONE', time.strftime('%F %T'), flush=True)
    status = json.loads(STATE.read_text()) if STATE.exists() else {
        'data': str(DATA), 'device': a.device, 'epochs_max': 300, 'eval_step': 5, 'stopping_step': 4, 'budget_frac': 0.05, 'runs': {}}
    status.update(method=a.method, seeds=a.seeds, planned_training_runs=len(plan))
    for seed, model in plan:
        src = BASE/'interventions'/f'{a.method}-s{seed}'
        if not (src/'train_edited.csv').exists():
            log = BASE/'logs'/f'intervene-{a.method}-s{seed}.log'
            cmd = [PY, str(INTERVENE), '--data', str(DATA), '--out', str(src), '--seed', str(seed), '--budget_frac', '0.05', '--method', a.method]
            print('START intervene', a.method, seed, flush=True)
            with log.open('w') as f: p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=ENV)
            if p.returncode: sys.exit(f'intervention failed; see {log}')
            info = json.loads((src/'manifest.json').read_text())
            info['source_branch'] = 'yunji'; info['source_commit'] = (BASE/'code/yunji/COMMIT').read_text().strip()
            (src/'provenance.json').write_text(json.dumps(info, indent=2)+'\n')
        name = f'{a.method}-5pct-{model}-s{seed}'
        run = BASE/'runs'/name; run.mkdir(parents=True, exist_ok=True)
        result = BASE/'results'/(name+'.csv'); result.parent.mkdir(exist_ok=True)
        entry = status['runs'].setdefault(name, {})
        if result.exists() and (run/'topk.csv').exists() and entry.get('state') == 'completed': continue
        if not (run/'train_edited.csv').exists(): os.link(src/'train_edited.csv', run/'train_edited.csv')
        if not (run/'manifest.json').exists(): (run/'manifest.json').write_text((src/'manifest.json').read_text())
        log = BASE/'logs'/(name+'.log')
        cmd = [PY, str(CODE/'src/run_backbone.py'), '--data', str(DATA), '--run', str(run), '--backbone', model, '--seed', str(seed),
               '--topk', '50', '--config', str(CODE/'config'/f'{model.lower()}.yaml'), '--device', a.device, '--eval_step', '5', '--stopping_step', '4']
        entry.update(state='running', seed=seed, started=time.time(), command=cmd, log=str(log)); save(status)
        print('START', name, time.strftime('%F %T'), flush=True)
        with log.open('a') as f:
            p = subprocess.run(cmd, cwd=CODE, env=ENV, stdout=f, stderr=subprocess.STDOUT)
            if p.returncode == 0:
                p = subprocess.run([PY, str(CODE/'src/evaluate.py'), '--data', str(DATA), '--run', str(run), '--results', str(result), '--ks', '10', '20', '50'],
                                   cwd=CODE, env=ENV, stdout=f, stderr=subprocess.STDOUT)
        entry.update(state='completed' if p.returncode == 0 else 'failed', exit_code=p.returncode, finished=time.time()); save(status)
        print(entry['state'].upper(), name, time.strftime('%F %T'), flush=True)
    print('QUEUE FINISHED', flush=True)


if __name__ == '__main__':
    main()
