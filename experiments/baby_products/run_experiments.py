"""Sequential, resumable full-data training; no subsampling or epoch reduction."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=Path(os.environ.get('BABY_EXPERIMENT_DIR', str(ROOT/'runs/baby_products'))).resolve()
DATA=ROOT/'data/amazon_baby_products'
PY=sys.executable
CODE=BASE/'code/method_coserec'
METHODS=['baseline','random_drop','random_add','repeat_add','uniform_prune','coserec']
MODELS=['BPR','LightGCN','SASRec']
# shard -> (methods, backbones). B, C, D, E and F cover BPR/LightGCN only; their SASRec runs are shards K, I, H, G and J.
SHARDS={'A':(['baseline'],['BPR','LightGCN']), 'B':(['random_drop'],['BPR','LightGCN']), 'C':(['random_add'],['BPR','LightGCN']), 'D':(['repeat_add'],['BPR','LightGCN']),
        'E':(['uniform_prune'],['BPR','LightGCN']), 'F':(['coserec'],['BPR','LightGCN']), 'G':(['uniform_prune'],['SASRec']),
        'H':(['repeat_add'],['SASRec']), 'I':(['random_add'],['SASRec']),
        'J':(['coserec'],['SASRec']), 'K':(['random_drop'],['SASRec']), 'L':(['baseline'],['SASRec'])}
ENV=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',MPLCONFIGDIR='/workspace/.cache/matplotlib')
STATE=BASE/'training-status.json'
def save(status):
    tmp=STATE.with_suffix('.tmp'); tmp.write_text(json.dumps(status,indent=2)+'\n'); tmp.replace(STATE)
def main():
    global STATE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=None)
    parser.add_argument('--backbones', nargs='+', choices=MODELS, default=None)
    parser.add_argument('--shard', choices=[*SHARDS,'all'], default='A')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=1, help='seed 1 is the original experiment; other seeds use separate names and status file')
    parser.add_argument('--dry-run', action='store_true')
    args=parser.parse_args()
    if args.seed!=1: STATE=BASE/f'training-status-s{args.seed}.json'
    shard_methods,shard_backbones=(METHODS,MODELS) if args.shard=='all' else SHARDS[args.shard]
    selected=args.methods if args.methods is not None else shard_methods
    if args.backbones is None: args.backbones=shard_backbones
    if args.dry_run:
        for model in args.backbones:
            for method in selected: print(method, model, f'seed={args.seed} budget=5% device='+args.device)
        return
    BASE.mkdir(parents=True,exist_ok=True)
    (BASE/'logs').mkdir(exist_ok=True)
    status={'data':str(DATA),'device':args.device,'epochs_max':300,'eval_step':5,'stopping_step':4,'seed':args.seed,'budget_frac':0.05,'runs':{}}
    if STATE.exists(): status=json.loads(STATE.read_text())
    status.update(shard=args.shard, planned_training_runs=len(selected)*len(args.backbones), selected_methods=selected, selected_backbones=args.backbones)
    for model in args.backbones:
        for method in selected:
            name=f'{method}-'+('0' if method=='baseline' else '5pct')+f'-{model}-s{args.seed}'
            run=BASE/'runs'/name; run.mkdir(parents=True,exist_ok=True)
            result=BASE/'results'/(name+'.csv'); result.parent.mkdir(exist_ok=True)
            source=BASE/'interventions'/f'{method}-s{args.seed}'
            entry=status['runs'].setdefault(name,{})
            # Successful evaluation is the completion marker, not just a PID or a checkpoint.
            if result.exists() and (run/'topk.csv').exists() and entry.get('state')=='completed': continue
            if not (run/'train_edited.csv').exists(): os.link(source/'train_edited.csv',run/'train_edited.csv')
            if not (run/'manifest.json').exists(): (run/'manifest.json').write_text((source/'manifest.json').read_text())
            log=BASE/'logs'/(name+'.log')
            cmd=[PY,str(CODE/'src/run_backbone.py'),'--data',str(DATA),'--run',str(run),'--backbone',model,'--seed',str(args.seed),'--topk','50','--config',str(CODE/'config'/f'{model.lower()}.yaml'),'--device',args.device,'--eval_step','5','--stopping_step','4']
            entry.update(state='running',started=time.time(),command=cmd,log=str(log)); save(status)
            print('START',name,flush=True)
            with log.open('a') as f:
                p=subprocess.run(cmd,cwd=CODE,env=ENV,stdout=f,stderr=subprocess.STDOUT)
                if p.returncode==0:
                    p=subprocess.run([PY,str(CODE/'src/evaluate.py'),'--data',str(DATA),'--run',str(run),'--results',str(result),'--ks','10','20','50'],cwd=CODE,env=ENV,stdout=f,stderr=subprocess.STDOUT)
            entry.update(state='completed' if p.returncode==0 else 'failed',exit_code=p.returncode,finished=time.time()); save(status)
            print(entry['state'].upper(),name,flush=True)
    print('QUEUE FINISHED',flush=True)
if __name__=='__main__': main()
