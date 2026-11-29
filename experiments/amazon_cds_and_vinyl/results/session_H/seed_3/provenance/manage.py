"""Run assignment H seeds 2,3 sequentially, preserving supplied code/config/data."""
import csv, datetime as dt, fcntl, gzip, hashlib, json, os, re, shutil, subprocess, sys, traceback, zipfile
from pathlib import Path
SHARED=Path('/workspace/experiment_h')
sys.path.insert(0,str(SHARED))
import run_assigned as base
ROOT=SHARED/'additional_seeds'
OUT=Path('/workspace/experiments/amazon_cds_and_vinyl/results/session_H')
DOWN=Path('/workspace/downloads/session_H')
PY=SHARED/'venv/bin/python'
CODE=base.CODE
DATA=base.DATA
SETTINGS=dict(device='cpu',budget_frac=.05,epochs=300,eval_step=5,stopping_step=4,valid_metric='NDCG@20',topk=50,ks=[10,20,50],train_batch_size=2048,eval_batch_size=4096,max_item_list_length=50)
FIXED=[CODE/'src/run_backbone.py',CODE/'src/evaluate.py',CODE/'config/sasrec.yaml',SHARED/'inputs/yunji_code_only/yunji/src/intervene.py']
def dump(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def paths(seed):
 r=ROOT/f'seed_{seed}';return r,r/f'runs/repeat_add-5pct-SASRec-s{seed}',OUT/f'seed_{seed}',DOWN/f'seed_{seed}'
def check():
 inventory=json.loads((SHARED/'input_inventory.json').read_text())
 for name,record in inventory.items():assert base.sha(DATA/name)==record['sha256'],name
 for p,h in json.loads((ROOT/'fixed-source-sha256.json').read_text()).items():assert base.sha(Path(p))==h,p

def refresh(seed):
 r,run,o,d=paths(seed);o.mkdir(parents=True,exist_ok=True);d.mkdir(parents=True,exist_ok=True)
 s=json.loads((r/'training-status.json').read_text());done=s['state']=='completed'
 shutil.copytree(r/'logs',o/'logs',dirs_exist_ok=True)
 for src,dst in [('training-status.json','training-status.json'),('reuse-audit.json','reuse-audit.json'),('resume-progress.json','resume-progress.json'),('resume-restoration.json','resume-restoration.json'),('interruption-before-resume.json','interruption-before-resume.json')]:
  if (r/src).exists():shutil.copy2(r/src,o/dst)
 (o/'manifests').mkdir(exist_ok=True);(o/'provenance').mkdir(exist_ok=True)
 for p in [ROOT/'manage.py',ROOT/'checkpoint_backbone.py',ROOT/'fixed-source-sha256.json']:
  shutil.copy2(p,o/'provenance'/p.name)
 for name in ['data-meta.json','data-sha256.json']:
  shutil.copy2(OUT/name,o/name)
 m=json.loads((run/'manifest.json').read_text()) if (run/'manifest.json').exists() else {}
 dump(o/'manifests/SASRec.json',dict(m,execution_state=s['state']))
 if (run/'train_edited.csv').exists():
  dump(o/'edited-train-sha256.json',{'SASRec':dict(local_path=str(run/'train_edited.csv'),sha256=base.sha(run/'train_edited.csv'),bytes=(run/'train_edited.csv').stat().st_size,seed=seed,budget_requested=m['budget_requested'],n_edits_actual=m['n_edits_actual'],n_train_before=m['n_train_before'],n_train_after=m['n_train_after'])})
 result=r/'test.csv';weights=[];table='| SASRec | '+s['state']+' | — | — | — | — | — | — | — | — |'
 if done:
  assert result.exists() and (run/'topk.csv').exists()
  rows=list(csv.DictReader(result.open()));assert len(rows)==1;row=rows[0]
  assert int(row['seed'])==seed and int(row['best_epoch'])==m['best_epoch']
  best=run/'recbole_ckpt/best.pth';assert best.exists()
  assert f'restored the best validation epoch ({m["best_epoch"]}) from best.pth' in (r/'logs/training.log').read_text()
  shutil.copy2(result,o/'metrics.csv')
  target=d/'SASRec-best-final.pth';shutil.copy2(best,target)
  weights=[dict(backbone='SASRec',checkpoint=best.name,bytes=best.stat().st_size,sha256=base.sha(best),local_path=str(best))]
  top=d/'SASRec-topk.csv.gz'
  with (run/'topk.csv').open('rb') as src,gzip.open(top,'wb') as dst:shutil.copyfileobj(src,dst)
  for p in [target,top]:p.with_suffix(p.suffix+'.sha256').write_text(f'{base.sha(p)}  {p.name}\n')
  dump(o/'downloads.json',dict(final_weights=str(target),topk_gzip=str(top),topk_csv_sha256=base.sha(run/'topk.csv')))
  table='| SASRec | completed | '+' | '.join(row[x+'@20'] for x in ['recall','ndcg','arp','aplt','tail_recall','tail_recall_support','gini','coverage'])+' |'
 elif not (o/'metrics.csv').exists():
  with (OUT/'metrics.csv').open() as f:header=f.readline()
  (o/'metrics.csv').write_text(header)
 dump(o/'weights.json',weights)
 elapsed=str(dt.datetime.fromisoformat(s['finished_utc'])-dt.datetime.fromisoformat(s.get('training_started_utc',s['started_utc']))) if s.get('finished_utc') else '미완료'
 (o/'README.md').write_text(f'''# CDS & Vinyl · H · repeat_add × SASRec · seed {seed}

상태: **{s['state']}**. 신규 실행 1건, 재사용 0건. 원본 seed 1 결과는 상위 session_H에 보존합니다.

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Tail support@20 | Gini@20 | Coverage@20 |
|---|---|---|---|---|---|---|---|---|---|
{table}

최적 epoch(0부터 시작): {m.get('best_epoch','미정')}. 검증 NDCG@20: {m.get('best_valid_score','미정')}. 소요 시간(학습·추천·평가, 대기 제외): {elapsed}.
원본 train 1,305,012행, valid/test 각 123,876행, item_stats 89,370행. 요청 편집 65,251건; 적용 {m.get('n_edits_actual','미생성')}건; 편집 후 {m.get('n_train_after','미생성')}행. 편집 seed와 학습 seed 모두 {seed}입니다. 평가 분할과 인기도 통계는 원본 그대로 사용합니다.

조건: {json.dumps(dict(SETTINGS,seed=seed),ensure_ascii=False)}.
고정 윤지 src/intervene.py --method repeat_add --budget_frac 0.05 및 고정 CoSeRec src/run_backbone.py·src/evaluate.py·config/sasrec.yaml을 사용합니다. 원본 코드와 설정은 수정하지 않습니다. 별도 checkpoint_backbone.py는 원래 Trainer.fit을 호출하고 매 epoch 모델·옵티마이저·난수·loader generator·조기 종료 상태를 저장합니다. 순차 실행 seed 2 → seed 3, 실패 시 자동 재시작하지 않습니다.

metrics.csv는 완료된 최종 테스트 K=10·20·50 결과를 바이트 그대로 복사합니다. weights.json은 Top-50에 실제 사용한 best.pth의 경로·크기·SHA-256을 기록합니다. 가중치와 Top-50 압축본은 {d}에 따로 보존합니다. 결과 ZIP은 같은 다운로드 폴더의 session_H-seed-{seed}-results.zip입니다.

누락: {'최종 산출물 누락 없음' if done else '최종 테스트·최적 가중치·Top-50은 아직 생성되지 않았습니다'}. 실제 로그는 logs/, 입력 해시는 data-sha256.json, 편집 train 해시는 edited-train-sha256.json, 실행 설정·상태는 training-status.json과 manifests/에 있습니다. 코드 ZIP의 선언 커밋과 기존 재사용 검토는 상위 session_H의 provenance 자료를 따릅니다.
''')
 files=sorted(p for p in o.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt')
 (o/'SHA256SUMS.txt').write_text(''.join(f'{base.sha(p)}  {p.relative_to(o)}\n' for p in files))
 archive=d/f'session_H-seed-{seed}-results.zip';tmp=archive.with_suffix('.tmp.zip')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(o.rglob('*')):
   if p.is_file():z.write(p,str(p.relative_to(Path('/workspace'))))
 tmp.replace(archive);archive.with_suffix('.zip.sha256').write_text(f'{base.sha(archive)}  {archive.name}\n')

def prepare():
 assert not (ROOT/'queue-status.json').exists(),'Already prepared; refusing overwrite'
 base.verify_inputs();dump(ROOT/'fixed-source-sha256.json',{str(p):base.sha(p) for p in FIXED})
 print('Assigned H repeat_add x SASRec: seed 2, seed 3; NEW=2 REUSED=0',flush=True)
 for seed in [2,3]:
  r,run,o,d=paths(seed);(r/'logs').mkdir(parents=True,exist_ok=True);run.mkdir(parents=True,exist_ok=True)
  s=dict(assignment='H',seed=seed,state='preparing',settings=dict(SETTINGS,seed=seed),new_runs=1,reused_runs=0,started_utc=base.now(),runner_pid=None,child_pid=None)
  dump(r/'training-status.json',s)
  dump(r/'reuse-audit.json',dict(reused=False,reason='No complete seed-specific result with matching split, edit seed, train seed and fixed settings found. Seed 1 differs in editing and training seed.',seed=seed))
  cmd=[str(PY),str(FIXED[3]),'--data',str(DATA),'--out',str(run),'--method','repeat_add','--budget_frac','0.05','--seed',str(seed)]
  with (r/'logs/editing.log').open('w') as f:
   f.write('COMMAND '+json.dumps(cmd)+'\n');f.flush();subprocess.run(cmd,cwd=FIXED[3].parent.parent,env=base.ENV,stdout=f,stderr=subprocess.STDOUT,check=True)
  m=json.loads((run/'manifest.json').read_text());assert (m['n_train_before'],m['budget_requested'],m['n_edits_actual'],m['n_train_after'],m['seed'])==(1305012,65251,65251,1370263,seed)
  s.update(state='queued',updated_utc=base.now(),train_edited_sha256=base.sha(run/'train_edited.csv'));dump(r/'training-status.json',s);refresh(seed)
 check();dump(ROOT/'queue-status.json',dict(state='prepared',seeds=[2,3],new_runs=2,reused_runs=0,updated_utc=base.now()))

def main(resume_seed=None):
 with (ROOT/'queue.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for seed in [2,3]:
   r,run,o,d=paths(seed);s=json.loads((r/'training-status.json').read_text())
   if s['state']=='completed':continue
   assert s['state']=='queued' or (seed==resume_seed and s['state']=='interrupted'), 'Refusing unauthorized restart'
   if resume_seed is not None: assert seed==resume_seed, 'Unexpected incomplete seed'
   check()
   if seed==resume_seed:
    checkpoint=run/'recbole_ckpt/latest-resume.pth';assert checkpoint.exists()
    dump(r/'interruption-before-resume.json',s)
    s.update(resumed_utc=base.now(),resume_checkpoint=str(checkpoint),resume_attempt=int(s.get('resume_attempt',0))+1)
    s.pop('error',None);s.pop('finished_utc',None)
   else: s['training_started_utc']=base.now()
   s.update(state='prepared',runner_pid=os.getpid())
   base.ROOT=r;base.RUN=run;base.RESULT=r/'test.csv';base.STATUS=r/'training-status.json'
   base.ENV.update(H_SEED_ROOT=str(r),H_SEED_RUN=str(run));base.ENV.pop('H_RESUME_CHECKPOINT',None)
   if seed==resume_seed: base.ENV['H_RESUME_CHECKPOINT']=str(checkpoint)
   def save(value):
    value['updated_utc']=base.now()
    if (r/'resume-progress.json').exists():value['last_completed_epoch']=json.loads((r/'resume-progress.json').read_text())['last_completed_epoch']
    dump(r/'training-status.json',value);dump(o/'training-status.json',value)
    dump(ROOT/'queue-status.json',dict(state=value['state'],active_seed=seed,runner_pid=os.getpid(),child_pid=value.get('child_pid'),updated_utc=value['updated_utc']))
   base.save=save;save(s)
   try:
    cmd=[str(PY),str(ROOT/'checkpoint_backbone.py'),'--data',str(DATA),'--run',str(run),'--backbone','SASRec','--seed',str(seed),'--topk','50','--config',str(CODE/'config/sasrec.yaml'),'--device','cpu','--epochs','300','--eval_step','5','--stopping_step','4']
    refresh(seed);rc=base.execute(cmd,'training',s)
    if rc:raise RuntimeError(f'training exit code {rc}')
    check();rc=base.execute([str(PY),str(CODE/'src/evaluate.py'),'--data',str(DATA),'--run',str(run),'--results',str(r/'test.csv'),'--ks','10','20','50'],'evaluation',s)
    if rc:raise RuntimeError(f'evaluation exit code {rc}')
    assert base.sha(run/'train_edited.csv')==s['train_edited_sha256'];check();s.update(state='completed',finished_utc=base.now())
   except BaseException as exc:
    traceback.print_exc();s.update(state='failed',error=repr(exc),finished_utc=base.now())
   save(s);refresh(seed)
   if s['state']!='completed':return
  dump(ROOT/'queue-status.json',dict(state='completed',seeds=[2,3],updated_utc=base.now()))
if __name__=='__main__':
 if sys.argv[1:] == ['prepare']:prepare()
 elif sys.argv[1:] == ['run']:main()
 elif sys.argv[1:] == ['resume','3']:main(resume_seed=3)
 elif len(sys.argv)==3 and sys.argv[1]=='refresh':refresh(int(sys.argv[2]))
 else:raise SystemExit('prepare | run | refresh SEED')
