"""Safely resume only assigned G after a confirmed interruption; never duplicate a live run."""
import os,json,hashlib,shutil,sys,subprocess,fcntl
from pathlib import Path
from datetime import datetime,timezone
B=Path('/workspace/cds_G_retry');R=B/'runs/uniform_prune-5pct-SASRec-s1';D=Path('/workspace/inputs/CDs_and_Vinyl_benchmark_data/amazon_cds_and_vinyl');PY='/workspace/venvs/recsys/bin/python'
def main():
 lock=(B/'recovery/maintenance.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 live=[]
 for proc in Path('/proc').iterdir():
  if not proc.name.isdigit():continue
  try:
   args=proc.joinpath('cmdline').read_bytes().decode(errors='replace').split('\0')
   if any(str(B/name) in args for name in ['resume_controller.py','resume_backbone.py']):live.append({'pid':int(proc.name),'args':args[:-1]})
  except (OSError,ProcessLookupError):continue
 if live:print(json.dumps({'action':'none','reason':'assigned_run_already_active','processes':live}));return
 state=json.loads((B/'training-status.json').read_text())
 if (B/'results/uniform_prune-5pct-SASRec-s1.csv').exists() and (R/'topk.csv').exists():
  print(json.dumps({'action':'none','reason':'final_artifacts_exist_verify_and_package'}));return
 if (R/'topk.csv').exists():
  print(json.dumps({'action':'none','reason':'topk_exists_verify_export_then_finish_evaluation_without_retraining'}));return
 def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
 assert sha(R/'train_edited.csv')==state['train_edited_sha256']
 for n,v in json.loads((B/'input_audit.json').read_text()).items():
  if isinstance(v,dict):assert sha(D/n)==v['sha256'],n
 for n,v in json.loads((B/'sequence_provenance.json').read_text())['unchanged_files'].items():assert sha(B/'code/method_coserec'/n)==v['original_sha256'],n
 sys.path.insert(0,str(B/'code/method_coserec/src'))
 import _compat,torch
 best=R/'recbole_ckpt/SASRec-resumed-best.pth';best_state=torch.load(best,map_location='cpu',weights_only=False)
 source=B/'recovery/latest.pth'
 if source.exists():cp=torch.load(source,map_location='cpu',weights_only=False)
 else:source=best;cp=best_state
 # Recovery's best-score state must agree with the best file that top-50 would load.
 if cp['best_valid_score']!=best_state['best_valid_score'] or cp['epoch']<best_state['epoch']:
  source=best;cp=best_state
 sessions=[int(p.name.split('_')[-1]) for p in (B/'recovery').glob('session_*') if p.is_dir()]
 num=max(sessions,default=0)+1;session=B/f'recovery/session_{num:03d}';session.mkdir()
 state.update(state='interrupted',training_process_alive=False,controller_process_alive=False,interruption_detected_utc=datetime.now(timezone.utc).isoformat(),interruption_reason='Confirmed missing training/controller processes; exact stop reason unknown unless logs show an error.')
 (session/'status-before-resume.json').write_text(json.dumps(state,indent=2));(B/'training-status.json').write_text(json.dumps(state,indent=2))
 target=session/'source-recovery.pth';shutil.copy2(source,target)
 pre=json.loads((B/'recovery/session_001/preflight.json').read_text())
 pre.update(source_checkpoint=str(target),source_checkpoint_sha256=sha(target),source_epoch_zero_based=cp['epoch'],resume_epoch_zero_based=cp['epoch']+1,best_valid_score=cp['best_valid_score'],resume_wrapper_sha256=sha(B/'resume_backbone.py'),rng_limitation=('This resume restores RNG state. The historical first resume without original RNG remains documented.' if 'rng' in cp else 'This checkpoint lacks RNG state; native model/optimizer/early-stopping resume changes the uninterrupted stochastic trajectory.'))
 (session/'preflight.json').write_text(json.dumps(pre,indent=2))
 env=dict(os.environ,CDS_G_RESUME_SESSION_DIR=str(session),PYTHONDONTWRITEBYTECODE='1')
 logfile=B/f'logs/resume-controller-{num:03d}.log'
 with logfile.open('a') as log:p=subprocess.Popen([PY,str(B/'resume_controller.py')],cwd=B,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
 result={'action':'resume_launched','session':num,'controller_pid':p.pid,'source_epoch_zero_based':cp['epoch'],'next_epoch_zero_based':cp['epoch']+1,'rng_available':'rng' in cp,'restoration_report':str(session/'restored-state.json'),'log':str(logfile)}
 with (B/'interruption-notifications.jsonl').open('a') as f:f.write(json.dumps(dict(result,detected_utc=datetime.now(timezone.utc).isoformat()))+'\n')
 print(json.dumps(result))
if __name__=='__main__':main()
