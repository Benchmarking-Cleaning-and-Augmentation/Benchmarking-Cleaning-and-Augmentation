"""Sequential A seed repetitions: four Pure runs, then four Baby Products runs."""
import argparse,fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
from repeat_common import *
ENV=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(RUNTIME/'.cache/matplotlib'))

def raw_run(job): return RUNTIME/job['dataset']/name(job)
def public_run(job): return PUBLIC/job['dataset']/name(job)

def worker(job,base):
    identity=verify_extension(base); pure_lock=json.loads((PURE/'protocol-lock.json').read_text())
    if os.environ.get('SEED_REPEAT_PARENT_PID')!=(PURE.parent.parent/'runs/kuairand_pure/pure-v1/.machine-queue.lock').read_text().strip():
        raise ValueError('worker requires its parent sequential queue')
    run=raw_run(job); pub=public_run(job);run.mkdir(parents=True,exist_ok=True);pub.mkdir(parents=True,exist_ok=True)
    if job['dataset']=='kuairand_pure':
        from pure_engine import execute
        from common import DATA
        manifest=execute(job['model'],'baseline',DATA,ROOT/'runs/kuairand_pure/pure-v1/edits',run,seed=job['seed'],
            lock_identity={'base_lock_sha256':sha(PURE/'protocol-lock.json'),'locked_code_commit':pure_lock['code_commit'],
                'base_inputs_signature':pure_lock['inputs_signature'],'inputs_signature':pure_lock['inputs_signature'],
                'seed_extension':True,'intervention_seed':None,'extension':'User-requested A baseline seed repetitions; original inputs fixed; extra adapter not independently L-reviewed','extension_lock_sha256':sha(LOCK),
                'repeat_protocol':identity['version'],'lock_sha256':sha(PURE/'protocol-lock.json')},status_path=pub/'manifest.json')
        for f in ['manifest.json','metrics.json','metrics.csv','epochs.csv','resolved_config.json']:
            shutil.copyfile(run/f,pub/f)
    else:
        code=Path(base)/'code/method_coserec'
        source=Path(base)/'interventions/baseline-s1'
        shutil.copyfile(source/'train_edited.csv',run/'train_edited.csv')
        manifest=json.loads((source/'manifest.json').read_text());manifest.update(seed=job['seed'],run_name=name(job),dataset='amazon_baby_products',state='running',backbone=job['model'],extension_lock_sha256=sha(LOCK),data_sha256=identity['baby']['data'],input_train_sha256=identity['baby']['baseline_train'],source_commit=identity['baby_source_commit'],source_hashes=identity['baby']['source'])
        save_json(run/'manifest.json',manifest);save_json(pub/'manifest.json',manifest)
        cmd=[sys.executable,str(code/'src/run_backbone.py'),'--data',str(BABY_DATA),'--run',str(run),
            '--backbone',job['model'],'--seed',str(job['seed']),'--topk','50','--config',str(code/'config'/f"{job['model'].lower()}.yaml"),
            '--device','cpu','--eval_step','5','--stopping_step','4']
        manifest['training_command']=cmd;manifest['source_config_sha256']=sha(code/'config'/f"{job['model'].lower()}.yaml")
        save_json(run/'manifest.json',manifest)
        subprocess.run(cmd,cwd=code,env=ENV,check=True)
        manifest=json.loads((run/'manifest.json').read_text());manifest.update(state='training_done',training_completed=True)
        save_json(run/'manifest.json',manifest);save_json(pub/'manifest.json',manifest)
        subprocess.run([sys.executable,str(code/'src/evaluate.py'),'--data',str(BABY_DATA),'--run',str(run),'--results',str(run/'metrics.csv'),'--ks','10','20','50'],cwd=code,env=ENV,check=True)
        import pandas as pd
        metrics=pd.read_csv(run/'metrics.csv')
        if len(metrics)!=1 or int(metrics.iloc[0]['seed'])!=job['seed'] or int(metrics.iloc[0]['n_users_with_truth'])!=150777: raise ValueError('Baby seed/support mismatch')
        checkpoints=list((run/'recbole_ckpt').glob('*.pth'))
        if len(checkpoints)!=1: raise ValueError('ambiguous Baby checkpoint')
        # Read only the checkpoint produced by this trusted worker, to retain resolved RecBole settings.
        import torch
        checkpoint=torch.load(checkpoints[0],map_location='cpu',weights_only=False)
        config=checkpoint['config'].final_config_dict
        save_json(run/'resolved_config.json',json.loads(json.dumps(config,default=str)))
        shutil.copyfile(run/'resolved_config.json',pub/'resolved_config.json')
        if int(config['seed'])!=job['seed']: raise ValueError('checkpoint configuration seed mismatch')
        manifest.update(state='completed',exit_code=0,training_completed=True,evaluation_completed=True,
            checkpoint_sha256=sha(checkpoints[0]),checkpoint_path=str(checkpoints[0]),resolved_config_sha256=sha(run/'resolved_config.json'),
            outputs={'topk.csv':sha(run/'topk.csv'),'metrics.csv':sha(run/'metrics.csv'),'checkpoint':sha(checkpoints[0])})
        save_json(run/'manifest.json',manifest);save_json(pub/'manifest.json',manifest)
        shutil.copyfile(run/'metrics.csv',pub/'metrics.csv')
    return manifest

def publish_snapshot():
    paths=['experiments/seed_repeats/results',*[f'experiments/{dataset}/results/extension_A_seed{seed}' for dataset in ['kuairand_pure','baby_products'] for seed in SEEDS]]
    present=[p for p in paths if (ROOT/p).exists()]
    subprocess.run(['git','add','--',*present],cwd=ROOT,check=True)
    staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
    if any(not any(p==base or p.startswith(base+'/') for base in paths) for p in staged): raise ValueError('unrelated staged changes')
    if staged: subprocess.run(['git','commit','-m','Record seed repetition progress and results for session A'],cwd=ROOT,check=True)
    for attempt in range(5):
        if subprocess.run(['git','push','origin','HEAD:youngmin'],cwd=ROOT).returncode==0:return
        remote=subprocess.check_output(['git','ls-remote','--heads','origin','youngmin'],cwd=ROOT,text=True).split()[0]
        import re
        if not re.fullmatch('[0-9a-f]{40}',remote):raise ValueError('invalid remote ref')
        subprocess.run(['git','fetch','origin',remote],cwd=ROOT,check=True);subprocess.run(['git','merge','--no-edit',remote],cwd=ROOT,check=True)
    raise RuntimeError('result push failed')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--baby-runtime',type=Path,default=ROOT/'runs/baby_products')
    p.add_argument('--dry-run',action='store_true');p.add_argument('--create-lock',action='store_true');p.add_argument('--publish',action='store_true')
    p.add_argument('--worker',action='store_true');p.add_argument('--dataset',choices=['kuairand_pure','baby_products']);p.add_argument('--model',choices=MODELS);p.add_argument('--seed',type=int,choices=SEEDS)
    a=p.parse_args()
    if a.create_lock:print(json.dumps(create_lock(a.baby_runtime),indent=2));return
    if a.dry_run:print(json.dumps(jobs(),indent=2));return
    if a.worker:
        if None in [a.dataset,a.model,a.seed]:p.error('worker requires dataset,model,seed')
        worker({'dataset':a.dataset,'method':'baseline','model':a.model,'seed':a.seed},a.baby_runtime);return
    if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()!='youngmin':raise ValueError('youngmin required')
    verify_extension(a.baby_runtime)
    machine=ROOT/'runs/kuairand_pure/pure-v1/.machine-queue.lock'
    with machine.open('w') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);handle.write(str(os.getpid()));handle.flush()
        PUBLIC.mkdir(parents=True,exist_ok=True)
        (RUNTIME/'.cache/matplotlib').mkdir(parents=True,exist_ok=True)
        from run_experiments import cgroup_value
        save_json(PUBLIC/'environment.json',{'cpu_max':cgroup_value('/sys/fs/cgroup/cpu.max'),'memory_max':cgroup_value('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory/memory.limit_in_bytes'),'device':'cpu','threads':4,'python':sys.version,'allocator_env':{key:os.environ.get(key) for key in ['LD_PRELOAD','MALLOC_CONF']},'extension_lock_sha256':sha(LOCK)})
        status_path=PUBLIC/'status.json';status=json.loads(status_path.read_text()) if status_path.exists() else {'state':'running','runs':{},'additional_planned':8,'reused_seed1':4,'scope':'A baseline BPR/LightGCN'}
        for job in jobs():
            verify_extension(a.baby_runtime)
            key=job['dataset']+'/'+name(job);entry=status['runs'].get(key,{})
            if entry.get('state')=='completed':
                from summarize import validate_completed
                validate_completed(job);continue
            if raw_run(job).exists() and any(raw_run(job).iterdir()):raise ValueError('partial existing run requires explicit review: '+key)
            if job['dataset']=='baby_products' and any(status['runs'].get(j['dataset']+'/'+name(j),{}).get('state')!='completed' for j in jobs() if j['dataset']=='kuairand_pure'):raise ValueError('Pure must finish before Baby')
            pub=public_run(job);pub.mkdir(parents=True,exist_ok=True)
            status.update(state='running',current=key);status['runs'][key]=dict(job,state='running',started=time.time());save_json(status_path,status)
            print('START',key,flush=True)
            command=[sys.executable,str(Path(__file__).resolve()),'--worker','--baby-runtime',str(a.baby_runtime),'--dataset',job['dataset'],'--model',job['model'],'--seed',str(job['seed'])]
            start=time.time()
            with (pub/'run.log.txt').open('a',buffering=1) as log:
                ret=subprocess.run(command,cwd=ROOT,env=dict(ENV,SEED_REPEAT_PARENT_PID=str(os.getpid())),stdout=log,stderr=subprocess.STDOUT).returncode
            status['runs'][key].update(state='completed' if ret==0 else 'failed',exit_code=ret,elapsed_seconds=time.time()-start,finished=time.time())
            if ret:status['state']='failed'
            save_json(status_path,status)
            from summarize import update_summary
            update_summary()
            if a.publish:publish_snapshot()
            if ret:raise SystemExit(ret)
            print('COMPLETED',key,flush=True)
        status.update(state='completed',current=None,additional_completed=8);save_json(status_path,status)
        from summarize import update_summary
        update_summary()
        if a.publish:publish_snapshot()

if __name__=='__main__':main()
