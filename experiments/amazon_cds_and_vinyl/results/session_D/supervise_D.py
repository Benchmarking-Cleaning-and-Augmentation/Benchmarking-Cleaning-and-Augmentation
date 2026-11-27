"""Observe existing training; restart only after confirmed exit. No concurrent training."""
import os,sys,json,time,subprocess,hashlib,shutil,fcntl,datetime,traceback
from pathlib import Path
R=Path(__file__).resolve().parent;C=R/'coserec/method_coserec';RUN=R/'runs/repeat_add-5pct-LightGCN-s1'
LOCK=(R/'supervisor.lock').open('w');fcntl.flock(LOCK,fcntl.LOCK_EX|fcntl.LOCK_NB)
ENV=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MPLCONFIGDIR=str(R/'cache/matplotlib'))
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(s):
 p=R/'supervisor-status.tmp';p.write_text(json.dumps(s,indent=2)+'\n');p.replace(R/'training-status.json')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def running():
 for p in Path('/proc').glob('[0-9]*/cmdline'):
  try:
   a=p.read_bytes().split(b'\0');args=[x.decode(errors='replace') for x in a]
   if len(args)>1 and 'python' in args[0] and any(str(R/name) in args for name in ['continue_lightgcn.py','run_D.py','resume_backbone.py']):return True
   if len(args)>1 and 'python' in args[0] and str(C/'src/run_backbone.py') in args:return True
  except OSError:pass
 return False
def event(kind,**kw):
 with (R/'interruption-events.jsonl').open('a') as f:f.write(json.dumps({'id':time.time_ns(),'utc':stamp(),'type':kind,**kw})+'\n')
 print(kind,kw,flush=True)
def call(cmd,env,s):
 with (R/'logs/LightGCN.log').open('a') as f:
  f.write('\nCOMMAND '+json.dumps(cmd)+'\n');f.flush()
  p=subprocess.Popen(cmd,cwd=C,env=env,stdout=f,stderr=subprocess.STDOUT);s['active_child_pid']=p.pid;s['active_command']=cmd;save(s);return p.wait()
absent=0
while True:
 try:
  s=json.loads((R/'training-status.json').read_text());e=s['runs']['LightGCN']
  if e['state']=='completed':
   subprocess.run([sys.executable,str(R/'collect_session_D.py')]);event('completed');break
  if running():absent=0;time.sleep(30);continue
  absent+=1
  if absent<3:time.sleep(30);continue
  # Both old queue and trainer are absent; no second writer remains.
  s=json.loads((R/'training-status.json').read_text());e=s['runs']['LightGCN']
  if e['state']=='completed':continue
  attempt=int(e.get('attempt',1));backup=R/'interrupted_attempts'/f'LightGCN_attempt{attempt}'
  if backup.exists():backup=backup.with_name(backup.name+'_'+str(time.time_ns()))
  log=R/'logs/LightGCN.log';sources=list((RUN/'recbole_ckpt').glob('*.pth'))
  recovery=RUN/'recbole_ckpt/recovery_latest.pth'
  chosen=recovery if recovery.exists() else max(sources,key=lambda p:p.stat().st_mtime) if sources else None
  event('interrupted',attempt=attempt,prior_state=e['state'],checkpoint=str(chosen) if chosen else None,reason='No matching training or queue process in three consecutive observations. Exact cause requires logs.')
  old=dict(e);old.update(state='interrupted',detected_utc=stamp());s.setdefault('previous_attempts',{}).setdefault('LightGCN',[]).append(old)
  RUN.rename(backup)
  if log.exists():log.rename(R/'logs'/f'LightGCN_attempt{attempt}_interrupted_{time.time_ns()}.log')
  RUN.mkdir();I=R/'interventions/repeat_add-s1';os.link(I/'train_edited.csv',RUN/'train_edited.csv');shutil.copyfile(I/'manifest.json',RUN/'manifest.json')
  cmd=list(old['training_command']);env=dict(ENV)
  if chosen:
   chosen=backup/chosen.relative_to(RUN);cmd[1]=str(R/'resume_backbone.py');env['CDS_D_RESUME_CHECKPOINT']=str(chosen)
   # Recovery references may use the pre-archive path. Preserve best at the new same path.
   best=backup/'recbole_ckpt/best-resumed.pth'
   if best.exists():
    (RUN/'recbole_ckpt').mkdir();shutil.copyfile(best,RUN/'recbole_ckpt/best-resumed.pth')
  else:cmd[1]=str(C/'src/run_backbone.py')
  e={'state':'training','attempt':attempt+1,'started_utc':stamp(),'training_command':cmd,'resume_checkpoint':str(chosen) if chosen else None,'restart_policy':'Continue saved model/optimizer/early-stop; restore RNG when available. Original checkpoint has no RNG; document limitation.'}
  s['runs']['LightGCN']=e;s['state']='running';save(s)
  event('recovery_started',attempt=attempt+1,checkpoint=e['resume_checkpoint'])
  rc=call(cmd,env,s);e['training_exit_code']=rc
  if rc:e.update(state='failed',failure_stage='training')
  else:
   e['state']='evaluating';save(s)
   ev=[sys.executable,str(C/'src/evaluate.py'),'--data',str(R/'cds/amazon_cds_and_vinyl'),'--run',str(RUN),'--results',str(R/'results/LightGCN_test.csv'),'--ks','10','20','50'];e['evaluation_command']=ev
   rc=call(ev,ENV,s);e['evaluation_exit_code']=rc;e['state']='completed' if rc==0 else 'failed'
   if rc==0:
    e['manifest']=json.loads((RUN/'manifest.json').read_text());e['artifacts_sha256']={p.name:sha(p) for p in [RUN/'manifest.json',RUN/'topk.csv',R/'results/LightGCN_test.csv']}
  e['finished_utc']=stamp();s['state']='completed' if e['state']=='completed' else 'finished_with_failures';save(s)
  subprocess.run([sys.executable,str(R/'collect_session_D.py')])
  if rc:
   event('failed',attempt=e['attempt'],exit_code=rc,stage=e.get('failure_stage','evaluation'));time.sleep(30)
  absent=0
 except Exception as exc:
  event('supervisor_error',error=repr(exc));traceback.print_exc();time.sleep(30)
