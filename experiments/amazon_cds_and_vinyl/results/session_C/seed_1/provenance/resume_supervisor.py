"""Run resumed LightGCN, retain its real exit status, then evaluate with supplied code."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
import run_queue as q

def main():
    lock=(q.BASE/'.queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    q.status=json.loads(q.STATE.read_text())
    prior=dict(q.status['runs']['LightGCN'])
    assert prior['state'] in ('interrupted','failed')
    q.status.setdefault('interrupted_attempts',[]).append({'backbone':'LightGCN',**prior})
    run=Path(prior['run_dir']);recovery=run/'resume_state/latest.pth'
    original=run/'recbole_ckpt/LightGCN-Nov-17-2026_01-24-45.pth'
    source=recovery if recovery.exists() else original
    with source.open('rb') as f:source_sha=hashlib.file_digest(f,'sha256').hexdigest()
    log=q.BASE/'logs/LightGCN-resume-3.log'
    entry={'state':'training','attempt':3,'run_dir':str(run),'log':str(log),
           'test_csv':str(q.BASE/'results/LightGCN_test.csv'),'started_at_utc':q.now(),
           'resume_checkpoint':str(source),'resume_checkpoint_sha256':source_sha,
           'resume_start_epoch':45,'recovery_checkpoint':str(recovery),
           'best_checkpoint_path':str(run/'resume_state/best-resumed.pth')}
    q.status['runs']['LightGCN']=entry
    q.status.update(queue_state='running',resume_policy='continue saved model, optimizer and stopping state; total max epochs stays 300',
                    session_export_detected_interruption=False,resume_started_at_utc=q.now())
    q.save()
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,q.stop)
    q.ENV['CDS_C_RESUME_CHECKPOINT']=str(source)
    cmd=list(prior['commands'][0]);cmd[1]=str(q.BASE/'resume_backbone.py')
    print('RESUME_START',q.now(),'source',source,flush=True)
    try:
        rc=q.execute(cmd,log,entry,'training')
        if rc==0:
            rc=q.execute([q.PY,str(q.CODE/'src/evaluate.py'),'--data',str(q.DATA),'--run',str(run),
                          '--results',entry['test_csv'],'--ks','10','20','50'],log,entry,'evaluating')
        if rc==0 and Path(entry['test_csv']).exists() and (run/'topk.csv').exists():
            entry.update(state='completed',completed_at_utc=q.now())
            with (run/'topk.csv').open('rb') as f:entry['topk_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
            q.status['queue_state']='completed'
        else:
            entry.update(state='failed',failed_at_utc=q.now())
            q.status['queue_state']='finished_with_failures'
            (q.BASE/'interruption-alert.json').write_text(json.dumps({'at_utc':q.now(),'state':'failed','exit_code':rc,'log':str(log)},indent=2)+'\n')
    except Exception:
        entry.update(state='failed',failed_at_utc=q.now(),error=traceback.format_exc())
        q.status['queue_state']='finished_with_failures'
        traceback.print_exc()
    q.save()
    print('RESUME_END',q.status['queue_state'],q.now(),flush=True)

if __name__=='__main__':main()
