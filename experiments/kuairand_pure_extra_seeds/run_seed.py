"""Sequential extra-seed runs of one Pure (method, backbones) assignment. NOT covered by protocol-lock.

Seed 1 stays in the locked queue (experiments/kuairand_pure/run_experiments.py). This driver only adds
seeds >= 2 for the same assignment, using impl/ (the locked code with the seed made a parameter).
Results go to experiments/kuairand_pure_extra_seeds/results/ and must not be merged into the 18-run
pure-v1 table without a protocol extension reviewed by L.
"""
import argparse, contextlib, fcntl, gc, hashlib, importlib.metadata, json, os, platform, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCKED = ROOT / 'experiments/kuairand_pure'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--method', default='uniform_prune')
    p.add_argument('--models', nargs='+', default=['BPR', 'LightGCN'], choices=['BPR', 'LightGCN', 'SASRec'])
    p.add_argument('--session', default='E')
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    if a.seed < 2: p.error('seed 1 belongs to the locked queue; use experiments/kuairand_pure/run_experiments.py')
    os.environ['PURE_EXTRA_SEED'] = str(a.seed)
    os.environ['PURE_EXTRA_METHODS'] = a.method
    sys.path.insert(0, str(HERE / 'impl'))
    import common, apply_methods, train  # fork modules, seed taken from PURE_EXTRA_SEED
    assert common.SEED == a.seed

    if subprocess.run(['pgrep', '-f', 'kuairand_pure/run_experiments.py'], capture_output=True).returncode == 0:
        raise SystemExit('locked Pure queue is still running on this machine; one queue per machine')

    lock = json.loads((LOCKED / 'protocol-lock.json').read_text())
    if not lock.get('ready'): raise SystemExit('protocol-lock is not ready=true')
    # Same data, mapping and evaluation files as the locked experiment.
    if common.files_under(common.DATA) != lock['inputs']['data']: raise SystemExit('data differs from the locked inputs')
    if sha(common.DATA / 'train_only/train.csv') != lock['inputs']['edits']['baseline/train_edited.csv']:
        raise SystemExit('pre-edit training events differ from the locked baseline')

    runtime = common.RUNTIME
    edits = runtime / 'edits'
    if not (edits / a.method / 'train_edited.csv').exists():
        apply_methods.apply(common.DATA / 'train_only', edits)
    edit_manifest = json.loads((edits / a.method / 'manifest.json').read_text())
    if edit_manifest['seed'] != a.seed or edit_manifest['removed'] + edit_manifest['added'] != edit_manifest['budget']:
        raise SystemExit('edit manifest does not match seed/budget')

    runtime.mkdir(parents=True, exist_ok=True)
    result_dir = HERE / f'results/session_{a.session}/seed{a.seed}'
    result_dir.mkdir(parents=True, exist_ok=True)
    state_path = result_dir / 'status.json'
    status = json.loads(state_path.read_text()) if state_path.exists() else {
        'session': a.session, 'extension': 'extra seed, outside protocol-lock', 'seed': a.seed, 'method': a.method, 'runs': {}}
    code_diff_sha = sha(HERE / 'code-diff.patch')
    with (runtime / '.queue.lock').open('w') as handle:
        try: fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit('another extra-seed queue is running for this seed')
        common.save_json(result_dir / 'environment.json', {
            'python': sys.version, 'platform': platform.platform(), 'device': a.device, 'threads': 4,
            'cpu_affinity': len(os.sched_getaffinity(0)),
            'packages': {k: importlib.metadata.version(k) for k in ['torch', 'recbole', 'numpy', 'pandas', 'scipy']},
            'allocator_env': {k: os.environ.get(k) for k in ['LD_PRELOAD', 'MALLOC_CONF', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']}})
        for model in a.models:
            name = f'{a.method}-{model}-s{a.seed}'
            run = runtime / 'runs' / name
            if status['runs'].get(name, {}).get('state') == 'completed': continue
            status['runs'][name] = {'state': 'running', 'started': time.time(), 'run': str(run)}
            common.save_json(state_path, status)
            print('START', name, flush=True)
            identity = {'extension': 'extra seed; implementation = locked pure-v1 code with seed parameterised (impl/, see code-diff.patch)',
                        'locked_code_commit': lock['code_commit'], 'locked_inputs_signature': lock['inputs_signature'],
                        'extra_seed_code_diff_sha256': code_diff_sha}
            try:
                with (result_dir / f'{name}.log.txt').open('a', buffering=1) as log, \
                        contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    manifest = train.execute(model, a.method, common.DATA, edits, run, a.device, False, identity,
                                             result_dir / f'{name}.manifest.json')
                for filename in ['manifest.json', 'metrics.json', 'metrics.csv', 'epochs.csv', 'resolved_config.json']:
                    shutil.copyfile(run / filename, result_dir / f'{name}.{filename}')
                status['runs'][name] = manifest
            except BaseException as e:
                status['runs'][name].update(state='failed', error=repr(e))
                common.save_json(state_path, status)
                raise
            finally: gc.collect()
            common.save_json(state_path, status)
            print('COMPLETED', name, flush=True)
        status['state'] = 'completed'
        common.save_json(state_path, status)


if __name__ == '__main__':
    main()
