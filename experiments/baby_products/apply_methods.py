import os, subprocess, sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=Path(os.environ.get('BABY_EXPERIMENT_DIR', str(ROOT/'runs/baby_products'))).resolve()
DATA=ROOT/'data/amazon_baby_products'
PY=sys.executable
METHODS=[('yunji',m,'src/intervene.py') for m in ['baseline','random_drop','random_add','repeat_add']]+[('yeji','uniform_prune','src/interventions/uniform_prune.py'),('method_coserec','coserec','src/interventions/coserec.py'),('method_coserec','coserec_insert','src/interventions/coserec_insert.py')]
def main():
    # Optional method names as arguments regenerate only those conditions.
    only=set(sys.argv[1:]); unknown=only-{m for _,m,_ in METHODS}
    if unknown: raise SystemExit(f'unknown methods: {sorted(unknown)}')
    for branch,method,script in METHODS:
        if only and method not in only: continue
        out=BASE/'interventions'/f'{method}-s1'
        cmd=[PY,str(BASE/'code'/branch/script),'--data',str(DATA),'--out',str(out),'--seed','1','--budget_frac','0.05']
        if script.endswith('intervene.py'): cmd+=['--method',method]
        log=BASE/'logs'/f'intervene-{method}.log'; log.parent.mkdir(exist_ok=True)
        print('START',method,flush=True)
        with log.open('w') as f: p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))
        if p.returncode: raise RuntimeError(f'{method} failed; see {log}')
        info=json.loads((out/'manifest.json').read_text())
        info['source_branch']=branch; info['source_commit']=(BASE/'code'/branch/'COMMIT').read_text().strip()
        (out/'provenance.json').write_text(json.dumps(info,indent=2)+'\n')
        print('DONE',method,info['n_train_after'],info['n_edits_actual'],flush=True)
if __name__=='__main__': main()
