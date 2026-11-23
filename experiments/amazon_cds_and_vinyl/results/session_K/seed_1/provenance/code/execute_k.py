"""Run only assigned K; preserve exact source and all failure information."""
import os,sys,json,time,subprocess,hashlib,pathlib,datetime,traceback
B=pathlib.Path('/workspace/cds_k'); C=B/'method-coserec_code_only/method_coserec'; D=B/'CDs_and_Vinyl_benchmark_data/amazon_cds_and_vinyl'; R=B/'run/random_drop-5pct-SASRec-s1'; P=str(B/'venv/bin/python')
S=B/'training-status.json'
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save():
 temp=S.with_suffix('.tmp'); temp.write_text(json.dumps(status,indent=2)+'\n');temp.replace(S)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
train=[P,'-u',str(C/'src/run_backbone.py'),'--data',str(D),'--run',str(R),'--backbone','SASRec','--seed','1','--topk','50','--config',str(C/'config/sasrec.yaml'),'--device','cpu','--epochs','300','--eval_step','5','--stopping_step','4']
resume=json.loads((B/'resume_override.json').read_text())
train += ['--resume_checkpoint',resume['checkpoint']]
evaluate=[P,'-u',str(C/'src/evaluate.py'),'--data',str(D),'--run',str(R),'--results',str(B/'results/random_drop-5pct-SASRec-s1.csv'),'--ks','10','20','50']
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',MPLCONFIGDIR=str(B/'.cache/matplotlib'),LD_PRELOAD='/lib/x86_64-linux-gnu/libjemalloc.so.2',MALLOC_CONF='oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1')
prov={'assigned':'K','method':'random_drop','backbone':'SASRec','new_runs':1,'reused_runs':0,'data':json.loads((B/'input_audit.json').read_text()),'edit_manifest':json.loads((R/'manifest.json').read_text()),'train_edited_sha256':sha(R/'train_edited.csv'),'source_commits_declared_by_attached_sources_json':json.loads((B/'youngmin_protocol_only/youngmin/experiments/baby_products/sources.json').read_text()),'source_verification':'Uploaded snapshots used; sequences.py replaced by exact yeji snapshot as authorized by user. No .git history provided; source commit identities declared, not independently verified.','source_file_sha256':{},'train_command':train,'evaluate_command':evaluate,'environment_overrides':{k:env[k] for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','LD_PRELOAD','MALLOC_CONF']},'settings':{'device':'cpu','seed':1,'epochs_max':300,'eval_step':5,'stopping_step':4,'valid_metric':'NDCG@20','topk':50,'test_ks':[10,20,50],'train_batch_size':2048,'eval_batch_size':4096,'export_batch':512},'created_utc':now()}
prov['resume_override']=resume
prov['source_verification'] += ' Checkpoint resume CLI/loader added under user authorization; see resume_override.'
prov['sequence_override']=json.loads((B/'sequence_override.json').read_text())
for root in [C,B/'yunji_code_only/yunji']:
 for p in root.rglob('*'):
  if p.is_file(): prov['source_file_sha256'][str(p.relative_to(B))]=sha(p)
(B/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
(R/'train_edited.sha256').write_text(prov['train_edited_sha256']+'  train_edited.csv\n')
subprocess.run([P,'-m','pip','freeze'],stdout=(B/'environment-freeze.txt').open('w'))
status={'assigned':'K random_drop × SASRec','new_runs':1,'reused_runs':0,'state':'starting','started_utc':now(),'resumed_from':resume,'epochs_completed_before_resume':resume['resume_epoch_zero_based'],'controller_pid':os.getpid(),'train_command':train,'evaluate_command':evaluate,'log':str(B/'logs/train-SASRec.log'),'final_test_csv':None,'topk':None}; save()
try:
 for stage,cmd,log in [('training',train,'train-SASRec.log'),('evaluation',evaluate,'evaluate-SASRec.log')]:
  status.update(state=stage,stage_started_utc=now());save()
  with (B/'logs'/log).open('a') as f:
   f.write('\nSTART '+now()+'\n'+json.dumps(cmd)+'\n');f.flush()
   process=subprocess.Popen(cmd,cwd=C,env=env,stdout=f,stderr=subprocess.STDOUT)
   status['child_pid']=process.pid;save()
   rc=process.wait()
   f.write('\nEXIT '+str(rc)+' '+now()+'\n')
  status[stage+'_exit_code']=rc;save()
  if rc!=0:
   status.update(state='failed',failed_stage=stage,exit_code=rc,finished_utc=now());save(); break
 else:
  status.update(state='completed',finished_utc=now(),final_test_csv=str(B/'results/random_drop-5pct-SASRec-s1.csv'),topk=str(R/'topk.csv'));save()
except BaseException:
 status.update(state='interrupted',traceback=traceback.format_exc(),finished_utc=now());save();raise
finally:
 unchanged={name:sha(D/name)==info['sha256'] for name,info in prov['data'].items()};status['original_files_unchanged']=unchanged
 status['train_edited_sha256']=sha(R/'train_edited.csv');save()
 (B/'resource-final.json').write_text(json.dumps({p:pathlib.Path('/sys/fs/cgroup',p).read_text() for p in ['memory.events','memory.peak','memory.max','cpu.max']},indent=2))
 print(json.dumps(status,indent=2),flush=True)
