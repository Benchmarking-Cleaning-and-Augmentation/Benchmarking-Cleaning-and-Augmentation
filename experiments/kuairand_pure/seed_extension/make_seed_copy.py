"""Build a patched, untracked copy of the Pure runner that varies the seed. Not part of the locked pure-v1 protocol.

The ready protocol-lock fixes seed=1 inside code that it hashes, so the committed code is never edited. This script
copies it to runs/kuairand_pure/seed_ext/seed<N>/ and changes only what a different seed needs:

  * plan.json / config.json seed -> N (queue seed, model init, negative sampling)
  * apply_methods.py: coserec edit sampled with seed N (synthetic event ids already carry s<N>), coserec only
  * common.py: seed-specific runtime (edits/runs) while reading the SAME prepared data of pure-v1
  * run_experiments.py: run names -s<N>, results under results/extension_<shard>_seed<N> (never session_*, like L's extension_L), no lock gate,
    base lock recorded as provenance, and the SAME machine flock as the official queue
  * train.py: manifest seed from the config

Usage (repository root):  python experiments/kuairand_pure/seed_extension/make_seed_copy.py --seed 2
"""
import argparse, difflib, shutil
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parents[1]


def sub(text, old, new, name, count=1):
    if text.count(old) != count:
        raise SystemExit(f'{name}: expected {count} match(es), found {text.count(old)} for {old[:70]!r}')
    return text.replace(old, new)


def build(seed):
    dst = ROOT / f'runs/kuairand_pure/seed_ext/seed{seed}'
    if dst.exists():
        raise SystemExit(f'{dst} exists; refusing to overwrite')
    dst.mkdir(parents=True)
    for p in [*SRC.glob('*.py'), SRC / 'config.json', SRC / 'plan.json', SRC / 'PROTOCOL.md', SRC / 'requirements.txt']:
        shutil.copyfile(p, dst / p.name)
    patched = {}

    def edit(name, pairs):
        t = (dst / name).read_text()
        for old, new, *c in pairs:
            t = sub(t, old, new, name, *(c or [1]))
        (dst / name).write_text(t)
        patched[name] = t

    edit('plan.json', [('  "seed": 1,', f'  "seed": {seed},')])
    edit('config.json', [('"seed": 1,', f'"seed": {seed},')])
    edit('common.py', [
        ('ROOT = HERE.parents[1]', 'ROOT = HERE.parents[3]'),
        ("RUNTIME = ROOT / 'runs/kuairand_pure/pure-v1'", f"RUNTIME = ROOT / 'runs/kuairand_pure/pure-v1-seed{seed}'"),
        ("DATA = RUNTIME / 'data'", "DATA = ROOT / 'runs/kuairand_pure/pure-v1/data'"),
    ])
    edit('apply_methods.py', [
        ('import argparse\n', 'import argparse, json\n'),
        ('def neighbors(', "SEED=json.loads((Path(__file__).parent/'plan.json').read_text())['seed']\n\ndef neighbors("),
        ('d,budget=edit(train,negative,nitems,method)', 'd,budget=edit(train,negative,nitems,method,SEED)'),
        ("'seed':1,'input_sha256'", "'seed':SEED,'input_sha256'"),
        ('    for method in METHODS:\n        d,budget', "    for method in ('coserec',):\n        d,budget"),
    ])
    edit('train.py', [("model=model_name,seed=1,", "model=model_name,seed=c['seed'],")])
    note = ("seed varied locally by user decision with a patched copy of the locked runner; "
            "the ready protocol-lock covers seed 1 only")
    edit('run_experiments.py', [
        ("        from protocol_lock import verify\n        lock=None if a.smoke else verify(HERE/'protocol-lock.json')\n",
         "        lock=None if a.smoke else json.loads((ROOT/'experiments/kuairand_pure/protocol-lock.json').read_text())\n"),
        ("            if not a.smoke: verify(HERE/'protocol-lock.json')\n", "            pass\n"),
        ("HERE/'protocol-lock.json'", "ROOT/'experiments/kuairand_pure/protocol-lock.json'", 2),
        ("with (RUNTIME/'.machine-queue.lock').open('w') as handle:",
         "with (ROOT/'runs/kuairand_pure/pure-v1/.machine-queue.lock').open('w') as handle:"),
        ('-s1"; run=', '-s{job[\'seed\']}"; run='),
        ("result_dir=HERE/'results'/('smoke_A' if a.smoke else 'session_'+a.shard)",
         "result_dir=ROOT/'experiments/kuairand_pure/results'/('smoke_A' if a.smoke else 'extension_'+a.shard+'_seed'+str(jobs[0]['seed']))"),
        ("'inputs_signature':lock['inputs_signature']}",
         f"'inputs_signature':lock['inputs_signature'],'seed_extension':True,'seed_extension_note':{note!r}}}"),
    ])
    diff = []
    for name, text in patched.items():
        diff += difflib.unified_diff((SRC / name).read_text().splitlines(True), text.splitlines(True),
                                     f'locked/{name}', f'seed{seed}/{name}')
    (dst / 'SEED_EXTENSION.patch').write_text(''.join(diff))
    print(f'built {dst.relative_to(ROOT)}; patch lines: {len(diff)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True)
    s = ap.parse_args().seed
    if s == 1:
        raise SystemExit('seed 1 is the locked run; use run_experiments.py')
    build(s)
