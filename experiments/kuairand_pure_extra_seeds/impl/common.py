"""Pure-only paths, stable serialization and artifact identities."""
from pathlib import Path
import hashlib, json, os, subprocess
import pandas as pd
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCKED_HERE = ROOT / 'experiments/kuairand_pure'
SEED = int(os.environ.get('PURE_EXTRA_SEED', '1'))
# Locked data and mapping are shared read-only; edits, runs and scores of this seed live apart.
DATA = ROOT / 'runs/kuairand_pure/pure-v1/data'
RUNTIME = ROOT / f'runs/kuairand_pure/extra_seeds/s{SEED}'
METHODS = ('baseline','random_drop','random_add','repeat_add','uniform_prune','coserec')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def save_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)

def csv(frame, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,index=False,lineterminator='\n')

def ordered(frame):
    return frame.sort_values(['timestamp','event_id'],kind='stable').reset_index(drop=True)

def read(path):
    return pd.read_csv(path, dtype={'event_id':str})

def git_commit():
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()

def files_under(path):
    return {str(p.relative_to(path)):sha(p) for p in sorted(Path(path).rglob('*')) if p.is_file()}
