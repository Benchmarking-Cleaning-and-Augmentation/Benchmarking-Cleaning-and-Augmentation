"""Build impl/ from the locked experiments/kuairand_pure sources with seed made a parameter.

The locked directory is never modified: its code hashes are checked by protocol_lock.verify before
every job, so touching it (or adding a .py there) would break every session's queue. This script copies
the locked files and applies the *only* edits listed in PATCHES; each must match exactly once, so the
fork cannot silently drift. A unified diff against the locked sources is written to code-diff.patch.
"""
import difflib, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCKED = HERE.parent / 'kuairand_pure'
IMPL = HERE / 'impl'
COPY = ['common.py', 'apply_methods.py', 'models.py', 'train.py', 'evaluation.py']

PATCHES = {
    'common.py': [
        ("ROOT = HERE.parents[1]\nRUNTIME = ROOT / 'runs/kuairand_pure/pure-v1'\nDATA = RUNTIME / 'data'\n",
         "ROOT = HERE.parents[2]\nLOCKED_HERE = ROOT / 'experiments/kuairand_pure'\n"
         "SEED = int(os.environ.get('PURE_EXTRA_SEED', '1'))\n"
         "# Locked data and mapping are shared read-only; edits, runs and scores of this seed live apart.\n"
         "DATA = ROOT / 'runs/kuairand_pure/pure-v1/data'\n"
         "RUNTIME = ROOT / f'runs/kuairand_pure/extra_seeds/s{SEED}'\n"),
    ],
    'models.py': [
        ("from common import HERE\n", "from common import LOCKED_HERE, SEED\n"),
        ("c=json.loads((HERE/'config.json').read_text()); c.update(c[name]); c['model']=name; c['device']=device\n",
         "c=json.loads((LOCKED_HERE/'config.json').read_text()); c.update(c[name]); c['model']=name; c['device']=device\n"
         "    c['seed']=SEED  # the only configuration difference from the locked config\n"),
    ],
    'apply_methods.py': [
        ("import argparse\n", "import argparse, os\n"),
        ("from common import DATA, RUNTIME, METHODS, csv, ordered, read, save_json, sha\n",
         "from common import DATA, RUNTIME, METHODS, SEED, csv, ordered, read, save_json, sha\n"),
        ("def edit(train,negative,nitems,method,seed=1):", "def edit(train,negative,nitems,method,seed=SEED):"),
        ("    for method in METHODS:\n        d,budget=edit(train,negative,nitems,method)\n",
         "    wanted=os.environ.get('PURE_EXTRA_METHODS',','.join(METHODS)).split(',')\n"
         "    for method in [m for m in METHODS if m in wanted]:\n        d,budget=edit(train,negative,nitems,method)\n"),
        ("manifests[method]={'method':method,'seed':1,", "manifests[method]={'method':method,'seed':SEED,"),
    ],
    'train.py': [
        ("from common import DATA, RUNTIME, csv, files_under, git_commit, read, save_json, sha\n",
         "from common import DATA, LOCKED_HERE, RUNTIME, SEED, csv, files_under, git_commit, read, save_json, sha\n"),
        ("model=model_name,seed=1,\n", "model=model_name,seed=SEED,\n"),
        ("config_sha256=sha(Path(__file__).parent/'config.json')", "config_sha256=sha(LOCKED_HERE/'config.json')"),
    ],
}


def main():
    IMPL.mkdir(exist_ok=True)
    diff = []
    for name in COPY:
        original = (LOCKED / name).read_text()
        text = original
        for old, new in PATCHES.get(name, []):
            if text.count(old) != 1:
                raise SystemExit(f'{name}: patch must match exactly once: {old[:60]!r}')
            text = text.replace(old, new)
        (IMPL / name).write_text(text)
        diff += difflib.unified_diff(original.splitlines(True), text.splitlines(True),
                                     f'kuairand_pure/{name}', f'kuairand_pure_extra_seeds/impl/{name}')
    (HERE / 'code-diff.patch').write_text(''.join(diff))
    print('built', [p.name for p in sorted(IMPL.glob('*.py'))], 'diff lines', len(diff))


if __name__ == '__main__':
    main()
