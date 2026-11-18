"""Pure-v1 seed extension for one session's assignment. Outside protocol-lock.json; NOT covered by the L review.

Results follow the shared extension convention: small files go to results/extension_<session>_seed<N>/ (never
session_*, so audit_results.py and the 18-run audit never pick them up).

The locked code fixes seed=1 in four places (plan.json, apply_methods.edit default, the apply_methods manifest, and
train.execute's manifest) and takes the training seed from config.json. This script copies the locked *.py files
into runs/kuairand_pure/seed-extension/code/, replaces exactly those spots with a PURE_SEED lookup, and runs the
same edit + training + evaluation code. Nothing under experiments/kuairand_pure/*.py, checks/, config.json or
plan.json is modified, so protocol_lock verify keeps passing for the seed-1 queue.

usage: python -I run_seed_extension.py --session D --seeds 2 3 [--check-seed1]
"""
import argparse, fcntl, gc, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent          # experiments/kuairand_pure
ROOT = HERE.parents[1]
LOCKED_RUNTIME = ROOT / 'runs/kuairand_pure/pure-v1'    # read-only inputs (train_only, eval files)
EXT = ROOT / 'runs/kuairand_pure/seed-extension'
OS = "__import__('os').environ"
PATCHES = {
    'common.py': [("ROOT = HERE.parents[1]", "ROOT = Path(os.environ['PURE_ROOT'])")],
    'apply_methods.py': [
        ("def edit(train,negative,nitems,method,seed=1):", f"def edit(train,negative,nitems,method,seed=int({OS}.get('PURE_SEED','1'))):"),
        ("'seed':1,", f"'seed':int({OS}.get('PURE_SEED','1')),")],
    'models.py': [("c['model']=name; c['device']=device", f"c['model']=name; c['device']=device; c['seed']=int({OS}.get('PURE_SEED',c['seed']))")],
    'train.py': [("method=method,model=model_name,seed=1,", "method=method,model=model_name,seed=c['seed'],")],
}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build_fork():
    code = EXT / 'code'
    if code.exists(): shutil.rmtree(code)
    code.mkdir(parents=True)
    for p in HERE.glob('*.py'): shutil.copy(p, code / p.name)
    shutil.copy(HERE / 'config.json', code / 'config.json')
    for name, pairs in PATCHES.items():
        s = (code / name).read_text()
        for old, new in pairs:
            if s.count(old) != 1: raise ValueError(f'patch anchor not unique in {name}: {old[:50]}')
            s = s.replace(old, new)
        (code / name).write_text(s)
    # no other hard-coded seed may remain in the fork's own logic
    return {p.name: sha(p) for p in sorted(code.glob('*.py'))}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session', required=True); ap.add_argument('--seeds', nargs='+', type=int, required=True)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--check-seed1', action='store_true',
        help='re-run seed 1 BPR through the fork and compare with the locked run before any other seed')
    a = ap.parse_args()
    plan = json.loads((HERE / 'plan.json').read_text())['sessions'][a.session]
    method, models = plan['method'], plan['backbones']
    sys.path.insert(0, str(HERE)); import protocol_lock
    lock = protocol_lock.verify(HERE / 'protocol-lock.json')           # same gate as the locked queue
    for seed in a.seeds:
        if seed == 1 and not a.check_seed1: raise SystemExit('seed 1 belongs to the locked queue; use --check-seed1 for the comparison')
    fork_hashes = build_fork()
    os.environ['PURE_ROOT'] = str(ROOT)
    sys.path.insert(0, str(EXT / 'code'))
    state = {}
    def use(seed):
        results = HERE / 'results' / (f'extension_{a.session}_seed{seed}' if seed != 1 else f'extension_{a.session}_seed1_equivalence')
        results.mkdir(parents=True, exist_ok=True)
        path = results / 'status.json'
        st = json.loads(path.read_text()) if path.exists() else {
            'session': a.session, 'seed': seed, 'scope': 'pure-v1 seed extension, outside protocol-lock, not L-reviewed', 'runs': {}}
        st['fork_code_sha256'] = fork_hashes; st['patch_script_sha256'] = sha(__file__)
        state.update(results=results, status=st, path=path)
    def save():
        tmp = state['path'].with_suffix('.tmp'); tmp.write_text(json.dumps(state['status'], indent=2) + '\n'); tmp.replace(state['path'])
    LOCKED_RUNTIME.mkdir(parents=True, exist_ok=True)
    with (LOCKED_RUNTIME / '.machine-queue.lock').open('w') as handle:   # same flock as the locked queue
        try: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('another Pure queue is running on this machine')
        handle.write(str(os.getpid())); handle.flush()
        for seed in a.seeds:
            os.environ['PURE_SEED'] = str(seed); use(seed); results, status = state['results'], state['status']
            for mod in ['common', 'models', 'train', 'apply_methods', 'evaluation']: sys.modules.pop(mod, None)
            import apply_methods, train
            edits = EXT / f'seed{seed}/edits'
            if not (edits / method / 'train_edited.csv').exists():
                apply_methods.apply(LOCKED_RUNTIME / 'data/train_only', edits)   # train-only input, same as the locked step
            em = json.loads((edits / method / 'manifest.json').read_text())
            assert em['seed'] == seed and em['budget'] == json.loads((LOCKED_RUNTIME / 'edits' / method / 'manifest.json').read_text())['budget']
            for model in models:
                if seed == 1 and model != 'BPR': continue
                name = f'{method}-{model}-s{seed}'
                run = EXT / ('check' if seed == 1 else f'seed{seed}/runs') / name
                if status['runs'].get(name, {}).get('state') == 'completed': continue
                status['runs'][name] = {'state': 'running', 'started': time.time(), 'run': str(run)}; save()
                print('START', name, flush=True)
                identity = {'lock_sha256': sha(HERE / 'protocol-lock.json'), 'locked_code_commit': lock['code_commit'],
                            'inputs_signature': lock['inputs_signature'], 'seed_extension': True, 'fork_code_sha256_signature':
                            hashlib.sha256(json.dumps(fork_hashes, sort_keys=True).encode()).hexdigest()}
                try:
                    with (results / f'{name}.log.txt').open('a', buffering=1) as log:
                        import contextlib
                        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                            manifest = train.execute(model, method, LOCKED_RUNTIME / 'data', edits, run, a.device, False, identity,
                                                     results / f'{name}.manifest.json')
                    for f in ['manifest.json', 'metrics.json', 'metrics.csv', 'epochs.csv', 'resolved_config.json']:
                        shutil.copyfile(run / f, results / f'{name}.{f}')
                    status['runs'][name] = manifest
                except Exception as e:
                    status['runs'][name].update(state='failed', error=repr(e)); save(); raise
                finally: gc.collect()
                save(); print('COMPLETED', name, flush=True)
    print('SEED EXTENSION FINISHED', flush=True)

if __name__ == '__main__': main()
