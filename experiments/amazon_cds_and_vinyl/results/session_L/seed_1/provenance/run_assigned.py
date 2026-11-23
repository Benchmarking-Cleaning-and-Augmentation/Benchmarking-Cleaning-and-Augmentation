"""Run only assigned L baseline SASRec using unchanged attached source files."""
import os,sys,json,time,subprocess,hashlib,signal,traceback,zipfile
from pathlib import Path
R=Path(__file__).resolve().parent
D=R/'inputs/CDs_and_Vinyl_benchmark_data/amazon_cds_and_vinyl'
C=R/'inputs/method-coserec_code_only/method_coserec'
RUN=R/'runs/baseline-0-SASRec-s1'
PY=str(R/'venv/bin/python')
STATE=R/'training-status.json'
def save():
    t=STATE.with_suffix('.tmp');t.write_text(json.dumps(s,indent=2));t.replace(STATE)
def sha(p): return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
s={'condition':'baseline × SASRec','new_runs':1,'reused_runs':0,'state':'starting','started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'seed':1,'device':'cpu','budget_frac_requested':0.05,'budget_requested':65251,'n_edits_actual':0,'epochs_max':300,'eval_step':5,'stopping_step':4,'valid_metric':'NDCG@20','topk':50,'ks':[10,20,50],'train_batch_size':2048,'eval_batch_size':4096,'max_item_list_length':50,'runtime_notes':'4 CPU threads; jemalloc allocator; no training/evaluation/data reductions','train_edited_sha256':sha(RUN/'train_edited.csv')}
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',MPLCONFIGDIR=str(R/'cache/matplotlib'),LD_PRELOAD='/lib/x86_64-linux-gnu/libjemalloc.so.2',MALLOC_CONF='oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1')
train=[PY,str(C/'src/run_backbone.py'),'--data',str(D),'--run',str(RUN),'--backbone','SASRec','--seed','1','--topk','50','--config',str(C/'config/sasrec.yaml'),'--device','cpu','--epochs','300','--eval_step','5','--stopping_step','4']
evaluate=[PY,str(C/'src/evaluate.py'),'--data',str(D),'--run',str(RUN),'--results',str(R/'results/baseline-0-SASRec-s1-test.csv'),'--ks','10','20','50']
s['training_command']=train;s['evaluation_command']=evaluate;save()
(R/'runtime-environment.txt').write_text(subprocess.check_output([PY,'-m','pip','freeze'],text=True))
try:
    for stage,cmd,log in [('training',train,R/'logs/baseline-0-SASRec-s1.log'),('evaluating',evaluate,R/'logs/evaluate-baseline-0-SASRec-s1.log')]:
        s['state']=stage;save()
        with log.open('w') as f, (R/'logs/resources.jsonl').open('a') as resource:
            f.write(json.dumps({'command':cmd,'environment_overrides':{k:env[k] for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','LD_PRELOAD','MALLOC_CONF']}},indent=2)+'\n');f.flush()
            p=subprocess.Popen(cmd,cwd=C,env=env,stdout=f,stderr=subprocess.STDOUT)
            s['child_pid']=p.pid;save()
            while p.poll() is None:
                try:
                    proc=Path(f'/proc/{p.pid}/status').read_text()
                    rss=next((l for l in proc.splitlines() if l.startswith('VmRSS:')),'')
                    resource.write(json.dumps({'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'stage':stage,'pid':p.pid,'rss':rss,'cgroup_memory_current':Path('/sys/fs/cgroup/memory.current').read_text().strip(),'cgroup_memory_events':Path('/sys/fs/cgroup/memory.events').read_text()})+'\n');resource.flush()
                except FileNotFoundError: pass
                try:p.wait(timeout=30)
                except subprocess.TimeoutExpired:pass
        s[stage+'_exit_code']=p.returncode;save()
        if p.returncode:
            s['state']='failed';s['failed_stage']=stage;s['failure_reason']='Process exited with nonzero status; see stage log and resource events. No settings were reduced.';break
    else:
        s['state']='completed'
except BaseException:
    s['state']='interrupted';s['exception']=traceback.format_exc()
finally:
    s['finished_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    audit=json.loads((R/'input_audit.json').read_text());s['original_inputs_unchanged']=all(sha(D/n)==v['sha256'] for n,v in audit.items());s['memory_events_final']=Path('/sys/fs/cgroup/memory.events').read_text();save()
    (R/'manifest.json').write_text(json.dumps({'execution':s,'intervention_and_model':json.loads((RUN/'manifest.json').read_text()),'reuse_audit':json.loads((R/'reuse_audit.json').read_text()),'input_audit':audit},indent=2))
    files=[R/'manifest.json',STATE,R/'input_audit.json',R/'reuse_audit.json',R/'source_sha256.json',R/'baseline_verification.json',R/'train_sha256.txt',R/'runtime-environment.txt',R/'run_assigned.py']+list((R/'logs').glob('*'))+list((R/'results').glob('*'))+[RUN/'manifest.json',RUN/'train_edited.csv']
    if (RUN/'topk.csv').exists():files.append(RUN/'topk.csv')
    files+=list(C.glob('config/*.yaml'))+list(C.glob('src/*.py'))
    with zipfile.ZipFile(R/'L_baseline_SASRec_artifacts.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in files:
            if f.is_file():z.write(f,f.relative_to(R))
    print(json.dumps(s,indent=2),flush=True)
