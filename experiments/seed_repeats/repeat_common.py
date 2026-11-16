"""Paths and seed-extension integrity; the original Pure lock stays unchanged."""
import importlib.metadata,json,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PURE=HERE.parent/'kuairand_pure'
sys.path.insert(0,str(PURE))
from common import sha,save_json,git_commit
from protocol_lock import verify as verify_pure
RUNTIME=ROOT/'runs/seed_repeats/session_A'
PUBLIC=HERE/'results/session_A'
BABY_DATA=ROOT/'data/amazon_baby_products'
LOCK=HERE/'extension-lock.json'
MODELS=('BPR','LightGCN')
SEEDS=(2,3)

def code_hashes():
    files=[*HERE.glob('*.py'),*HERE.glob('checks/*.py'),HERE/'README.md']
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}

def baby_identity(base):
    code=Path(base)/'code/method_coserec'
    return {'data':{p.name:sha(p) for p in sorted(BABY_DATA.glob('*')) if p.is_file()},
        'baseline_train':sha(Path(base)/'interventions/baseline-s1/train_edited.csv'),
        'source':{str(p.relative_to(code)):sha(p) for p in sorted(code.rglob('*')) if p.is_file() and p.suffix in ['.py','.yaml']},
        'seed1_metrics':sha(ROOT/'experiments/baby_products/analysis/audited_metrics.csv')}

def create_lock(base):
    pure=verify_pure(PURE/'protocol-lock.json')
    baby=baby_identity(base)
    old=json.loads((ROOT/'experiments/baby_products/results/session_A/data-sha256.json').read_text())
    if baby['data']!=old or baby['baseline_train']!=old['train.csv']:raise ValueError('Baby input differs from original seed 1')
    from models import resolved_config
    configs={}
    for model in MODELS:
        for seed in SEEDS:
            config=resolved_config(model,'cpu');config['seed']=seed;configs[f'{model}-s{seed}']=config
    value={'version':'A-baseline-seed-repeats-v1','scope':'A baseline BPR and LightGCN only',
        'seeds':[1,2,3],'additional_seeds':list(SEEDS),'order':['kuairand_pure','baby_products'],
        'code_commit':git_commit(),'code':code_hashes(),'base_pure_lock_sha256':sha(PURE/'protocol-lock.json'),
        'base_pure_code_commit':pure['code_commit'],'base_pure_inputs_signature':pure['inputs_signature'],
        'base_pure_seed1_files':{str(p.relative_to(ROOT)):sha(p) for p in sorted((PURE/'results/session_A').glob('baseline-*.metrics.csv'))},
        'pure_resolved_configs':configs,'baby':baby,'baby_source_commit':json.loads((ROOT/'experiments/baby_products/sources.json').read_text())['method/coserec'],
        'packages':{p:importlib.metadata.version(p) for p in ['torch','recbole','numpy','pandas','scipy']},
        'authorization':'User requested KuaiRand total three seeds, then two additional seeds of original work; A assignment retained.',
        'independent_review':'Pure numerical functions retain L-reviewed source; additional seed adapter self-tested, not independently reviewed by L.'}
    save_json(LOCK,value);return value

def verify_extension(base):
    value=json.loads(LOCK.read_text()); verify_pure(PURE/'protocol-lock.json')
    if value['code']!=code_hashes(): raise ValueError('extension code changed')
    if value['base_pure_lock_sha256']!=sha(PURE/'protocol-lock.json'): raise ValueError('base Pure lock changed')
    if value['baby']!=baby_identity(base): raise ValueError('Baby input/source changed')
    for p,h in value['base_pure_seed1_files'].items():
        if sha(ROOT/p)!=h: raise ValueError('seed 1 result changed')
    for package,version in value['packages'].items():
        if importlib.metadata.version(package)!=version: raise ValueError('package version changed')
    subprocess.run(['git','merge-base','--is-ancestor',value['code_commit'],'HEAD'],cwd=ROOT,check=True)
    import hashlib
    for rel,h in value['code'].items():
        contents=subprocess.check_output(['git','show',value['code_commit']+':'+rel],cwd=ROOT)
        if hashlib.sha256(contents).hexdigest()!=h: raise ValueError('extension code not committed')
    return value

def jobs():
    return [{'dataset':dataset,'method':'baseline','model':model,'seed':seed}
        for dataset in ['kuairand_pure','baby_products'] for seed in SEEDS for model in MODELS]

def name(job): return f"baseline-{job['model']}-s{job['seed']}"
