"""Monitor resumed L training, evaluate with fixed source, package outcomes."""
import os,sys,time,json,subprocess,hashlib,shutil,traceback,zipfile,re,fcntl
from pathlib import Path
R=Path(__file__).resolve().parents[1];D=R/'inputs/CDs_and_Vinyl_benchmark_data/amazon_cds_and_vinyl';C=R/'inputs/method-coserec_code_only/method_coserec';RUN=R/'runs/baseline-0-SASRec-s1';PY=str(R/'venv/bin/python')
lock=(R/'resume/active.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
statepath=R/'training-status.json';s=json.loads(statepath.read_text())
assert s['state'] in ['interrupted','failed'],s['state']
resume_id=1+len(s.get('resumptions',[]));prefix=f'resume-{resume_id}'
latest=RUN/'recbole_ckpt/resume-latest.pth';best=RUN/'recbole_ckpt/resumed-best.pth'
original=RUN/'recbole_ckpt/SASRec-Nov-16-2026_06-12-27.pth'
source=latest if latest.exists() else original
if not best.exists():shutil.copy2(original,best)
now=lambda:time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
audit=json.loads((R/'input_audit.json').read_text())
assert all(sha(D/n)==v['sha256'] for n,v in audit.items())
assert sha(RUN/'train_edited.csv')==s['train_edited_sha256']
source_audit=json.loads((R/'source_sha256.json').read_text())
assert all(sha(R/p)==h for p,h in source_audit.items()),'Supplied sources changed'
record={'id':resume_id,'started_utc':now(),'source_checkpoint':str(source),'source_sha256':sha(source),'status':'starting','user_authorized_resume':True,'trajectory_note':'First checkpoint lacks RNG state. Model, optimizer and early stopping restored. See resume provenance.'}
s.setdefault('resumptions',[]).append(record);s.update(state='starting_resume',restarted=True,driver_pid=os.getpid(),active_resume_id=resume_id)
for key in ['finished_utc','failure_reason','failed_stage','exception','training_exit_code','evaluating_exit_code']:s.pop(key,None)

def save():
    s['updated_utc']=now();tmp=statepath.with_suffix('.tmp');tmp.write_text(json.dumps(s,indent=2));tmp.replace(statepath)
    data={'execution':s,'intervention_and_model':json.loads((RUN/'manifest.json').read_text()),'reuse_audit':json.loads((R/'reuse_audit.json').read_text()),'input_audit':audit}
    p=R/'manifest.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2));t.replace(p)

provenance=R/'resume'/f'{prefix}-provenance.json'
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',MPLCONFIGDIR=str(R/'cache/matplotlib'),LD_PRELOAD='/lib/x86_64-linux-gnu/libjemalloc.so.2',MALLOC_CONF='oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1',TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1',L_RESUME_SOURCE=str(source),L_RESUME_BEST=str(best),L_RESUME_LATEST=str(latest),L_RESUME_PROVENANCE=str(provenance))
train=[PY,str(R/'resume/resume_backbone.py'),'--data',str(D),'--run',str(RUN),'--backbone','SASRec','--seed','1','--topk','50','--config',str(C/'config/sasrec.yaml'),'--device','cpu','--epochs','300','--eval_step','5','--stopping_step','4']
evaluate=s['evaluation_command']
record['training_command']=train;record['evaluation_command']=evaluate
save()
try:
    for stage,cmd,log in [('training',train,R/'logs'/f'{prefix}-SASRec.log'),('evaluating',evaluate,R/'logs'/f'{prefix}-evaluate.log')]:
        s['state']=stage;record['status']=stage;s['active_log']=str(log);save()
        with log.open('x') as f,(R/'logs/resources.jsonl').open('a') as resource:
            f.write(json.dumps({'command':cmd,'resume_id':resume_id,'source_checkpoint':str(source),'original_sources_unchanged':True})+'\n');f.flush()
            p=subprocess.Popen(cmd,cwd=C,env=env,stdout=f,stderr=subprocess.STDOUT)
            s['child_pid']=p.pid;record['child_pid']=p.pid;save()
            while p.poll() is None:
                try:
                    proc=Path(f'/proc/{p.pid}/status').read_text();rss=next((l for l in proc.splitlines() if l.startswith('VmRSS:')),'')
                    resource.write(json.dumps({'time_utc':now(),'stage':stage,'resume_id':resume_id,'pid':p.pid,'rss':rss,'cgroup_memory_current':Path('/sys/fs/cgroup/memory.current').read_text().strip(),'cgroup_memory_events':Path('/sys/fs/cgroup/memory.events').read_text()})+'\n');resource.flush()
                    if stage=='training':
                        text=log.read_text(errors='replace');epochs=re.findall(r'epoch (\d+) training',text)
                        if epochs:s['last_completed_epoch_zero_based']=int(epochs[-1])
                    if provenance.exists():record['restoration']=json.loads(provenance.read_text())
                    save()
                except FileNotFoundError:pass
                try:p.wait(timeout=30)
                except subprocess.TimeoutExpired:pass
        record[stage+'_exit_code']=p.returncode;save()
        if p.returncode:
            s.update(state='failed',failed_stage=stage,failure_reason='Nonzero process exit; settings not reduced. See active stage log.');record['status']='failed';break
        if stage=='training':s['topk_export_completed']=(RUN/'topk.csv').exists()
    else:
        assert (RUN/'topk.csv').exists() and (R/'results/baseline-0-SASRec-s1-test.csv').exists()
        s.update(state='completed',final_test_completed=True,topk_export_completed=True);record['status']='completed'
except BaseException:
    s.update(state='interrupted',exception=traceback.format_exc());record['status']='interrupted'
finally:
    record['finished_utc']=now();s['original_inputs_unchanged']=all(sha(D/n)==v['sha256'] for n,v in audit.items());s['memory_events_final']=Path('/sys/fs/cgroup/memory.events').read_text();save()
    (R/'README.txt').write_text('Assigned L baseline × SASRec. State: '+s['state']+'\nSee manifest.json, training-status.json and resume provenance for interruption/resumption history.\nOnly completed with final_test_completed=true is final. Validation scores are not test scores.\n')
    files=[R/n for n in ['manifest.json','training-status.json','README.txt','input_audit.json','reuse_audit.json','archive_result_inventory.json','source_sha256.json','baseline_verification.json','train_sha256.txt','runtime-environment.txt','run_assigned.py']]
    files+=list((R/'logs').glob('*'))+list((R/'resume').glob('*.py'))+list((R/'resume').glob('*.json'))+list((R/'history').glob('*'))+list((R/'results').glob('*'))+[RUN/'manifest.json',RUN/'train_edited.csv']+list((C/'config').glob('*.yaml'))+list((C/'src').rglob('*.py'))
    if (RUN/'topk.csv').exists():files.append(RUN/'topk.csv')
    files+=list((RUN/'recbole_ckpt').glob('*.pth'))
    (R/'checkpoint_sha256.txt').write_text(''.join(sha(p)+'  '+str(p.relative_to(R))+'\n' for p in (RUN/'recbole_ckpt').glob('*.pth')));files.append(R/'checkpoint_sha256.txt')
    output=R/'L_baseline_SASRec_artifacts.zip';tmp=output.with_suffix('.tmp.zip')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            if p.is_file():z.write(p,p.relative_to(R))
    tmp.replace(output)
    packaging_log=R/'logs'/f'{prefix}-package-session-L.log'
    with packaging_log.open('w') as f:
        result=subprocess.run([PY,str(R/'package_session_L.py')],cwd=R,stdout=f,stderr=subprocess.STDOUT)
    s['session_packaging_exit_code']=result.returncode
    s['session_results_directory']='/workspace/experiments/amazon_cds_and_vinyl/results/session_L'
    s['session_results_zip']='/workspace/downloads/session_L/session_L_results.zip'
    save()
    print(json.dumps(s,indent=2),flush=True)
