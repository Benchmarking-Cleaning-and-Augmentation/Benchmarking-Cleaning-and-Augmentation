import os,json,subprocess,time,hashlib,traceback,fcntl,re
from pathlib import Path
from datetime import datetime,timezone
B=Path('/workspace/cds_G_retry');R=B/'runs/uniform_prune-5pct-SASRec-s1';PY='/workspace/venvs/recsys/bin/python'
lock=(B/'recovery/controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
SESSION=Path(os.environ.get('CDS_G_RESUME_SESSION_DIR',str(B/'recovery/session_002')))
SESSION_NUM=int(SESSION.name.rsplit('_',1)[1])
MARKER=f'=== RESUME SESSION {SESSION_NUM:03d} ==='
s=json.loads((SESSION/'status-before-resume.json').read_text());pre=json.loads((SESSION/'preflight.json').read_text())
def now():return datetime.now(timezone.utc).isoformat()
def save():
 p=B/'training-status.tmp';p.write_text(json.dumps(s,indent=2,ensure_ascii=False));p.replace(B/'training-status.json')
cmd=[PY,str(B/'resume_backbone.py'),*s['train_command'][2:]]
env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',MPLCONFIGDIR=str(B/'matplotlib'),LD_PRELOAD='/lib/x86_64-linux-gnu/libjemalloc.so.2',MALLOC_CONF='oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1',CDS_G_RESUME_CHECKPOINT=pre['source_checkpoint'],CDS_G_RESUME_SESSION_DIR=str(SESSION))
s.update(state='resuming',controller_pid=os.getpid(),controller_process_alive=True,training_process_alive=False,resume_session=SESSION_NUM,resume_started_utc=now(),resume_command=cmd,resume_from_epoch_zero_based=pre['resume_epoch_zero_based'],epochs_completed_before_interruption=s['epochs_completed'],epochs_completed=pre['resume_epoch_zero_based'],last_completed_epoch_zero_based=pre['source_epoch_zero_based'],rng_limitation=pre['rng_limitation'],training_exit_code=None)
s.pop('finished_utc',None);save()
m=json.loads((R/'manifest.json').read_text());m[f'resume_session_{SESSION_NUM:03d}']=pre;(R/'manifest.json').write_text(json.dumps(m,indent=2))
try:
 with (B/'logs/training.log').open('a') as log:
  log.write('\n'+MARKER+'\nCOMMAND '+json.dumps(cmd)+'\n');log.flush()
  p=subprocess.Popen(cmd,cwd=B,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  s.update(training_pid=p.pid,training_process_alive=True);save()
  with (B/'logs/resources.jsonl').open('a') as resource:
   while p.poll() is None:
    lines=(B/'logs/training.log').read_text(errors='replace').split(MARKER)[-1]
    s['last_checked_utc']=now();s['training_log_tail']='\n'.join(lines.splitlines()[-8:])
    done=re.findall(r'epoch (\d+) training',lines)
    if done:s.update(last_completed_epoch_zero_based=int(done[-1]),epochs_completed=int(done[-1])+1)
    restored=SESSION/'restored-state.json'
    if restored.exists():s.update(state='training',restored_state=json.loads(restored.read_text()))
    latest=B/'recovery/latest.json'
    if latest.exists():s['latest_recovery']=json.loads(latest.read_text())
    try:
     proc=Path(f'/proc/{p.pid}/status').read_text().splitlines();resource.write(json.dumps({'utc':now(),'resume_session':SESSION_NUM,'pid':p.pid,'memory_current':Path('/sys/fs/cgroup/memory.current').read_text().strip(),'memory_events':Path('/sys/fs/cgroup/memory.events').read_text().strip(),'process':[x for x in proc if x.startswith(('VmRSS:','VmHWM:','Threads:'))]})+'\n');resource.flush()
    except (FileNotFoundError,ProcessLookupError):pass
    save();time.sleep(10)
  s.update(training_exit_code=p.returncode,training_process_alive=False)
 if p.returncode:s.update(state='failed_training',finished_utc=now())
 else:
  s.update(state='evaluating');save()
  with (B/'logs/evaluation.log').open('a') as log:q=subprocess.run(s['evaluate_command'],cwd=B,env=env,stdout=log,stderr=subprocess.STDOUT)
  s.update(state='completed' if q.returncode==0 else 'failed_evaluation',evaluation_exit_code=q.returncode,finished_utc=now())
except BaseException:
 s.update(state='controller_error',error=traceback.format_exc(),finished_utc=now())
finally:
 s.update(controller_process_alive=False,topk_available=(R/'topk.csv').exists(),final_test_csv_available=(B/'results/uniform_prune-5pct-SASRec-s1.csv').exists());save()
 subprocess.run([PY,str(B/'package_snapshot.py')],cwd=B)
 subprocess.run([PY,str(B/'build_session_G.py')],cwd=B)
