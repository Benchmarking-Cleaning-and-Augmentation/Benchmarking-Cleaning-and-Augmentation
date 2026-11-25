"""Additional task E runs. Fixed model/intervention sources are never modified."""
import csv, datetime as dt, fcntl, gzip, hashlib, json, os, re, shutil, signal, subprocess, sys, time, traceback, zipfile
from pathlib import Path
B=Path(__file__).resolve().parent
CODE=B/'inputs_method-coserec_code_only/method_coserec'
DATA=B/'inputs_CDs_and_Vinyl_benchmark_data/amazon_cds_and_vinyl'
ROOT=Path('/workspace/experiments/amazon_cds_and_vinyl/results/session_E')
DL=Path('/workspace/downloads/session_E')
STATE=B/'seeds-2-3-status.json'
PYTHON=str(B/'venv/bin/python')
ENV=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',MPLCONFIGDIR=str(B/'.cache/matplotlib'))
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def dump(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for a in iter(lambda:f.read(8*1024*1024),b''):h.update(a)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def runpath(seed,model):return B/'runs'/f'uniform_prune-5pct-{model}-s{seed}'
def package(seed,status):
 out=ROOT/f'seed_{seed}';download=DL/f'seed_{seed}'
 out.mkdir(parents=True,exist_ok=True);download.mkdir(parents=True,exist_ok=True)
 entries={m:status['runs'][f'{m}-s{seed}'] for m in ['BPR','LightGCN']}
 dump(out/'training-status.json',dict(seed=seed,runs=entries,updated_at=now(),runner_pid=status.get('runner_pid')))
 shutil.copy2(DATA/'meta.json',out/'data-meta.json');shutil.copy2(B/'data-audit.json',out/'data-sha256.json')
 source=B/'interventions'/f'uniform_prune-s{seed}'
 edit=read(source/'manifest.json');edit['sha256']=sha(source/'train_edited.csv');edit['backbones']={m:dict(local_path=str(runpath(seed,m)/'train_edited.csv'),sha256=edit['sha256']) for m in entries}
 dump(out/'edited-train-sha256.json',edit)
 for sub in ['manifests','logs','config','protocol']:(out/sub).mkdir(exist_ok=True)
 shutil.copy2(B/'logs'/f'intervene-uniform_prune-s{seed}.log',out/'logs/intervention.log')
 for p in (ROOT/'protocol').iterdir():
  if p.is_file():shutil.copy2(p,out/'protocol'/p.name)
 for name in ['provenance.json','environment-freeze.txt'] :shutil.copy2(B/name,out/name)
 shutil.copy2(Path(__file__),out/'run_seeds_2_3.py')
 rows=[];weights=[];downloads=[];checks={};table=[];states=[]
 for model,e in entries.items():
  run=runpath(seed,model);manifest=read(run/'manifest.json');shutil.copy2(run/'manifest.json',out/'manifests'/f'{model}.json')
  shutil.copy2(CODE/'config'/f'{model.lower()}.yaml',out/'config'/f'{model.lower()}.yaml')
  for suffix in ['.log','-evaluate.log']:
   p=B/'logs'/f'{model}-s{seed}{suffix}'
   if p.exists():shutil.copy2(p,out/'logs'/p.name)
  states.append(f"| {model} | {e['state']} | {manifest.get('best_epoch','—')} | {manifest.get('best_valid_score','—')} | {e.get('elapsed_seconds','—')} |")
  if e['state']!='completed':continue
  with Path(e['test_csv']).open(newline='') as f:records=list(csv.DictReader(f))
  assert len(records)==1 and int(records[0]['seed'])==seed;rows.extend(records)
  matches=re.findall(r'restored the best validation epoch \((\d+)\) from (.+\.pth)',(B/'logs'/f'{model}-s{seed}.log').read_text());assert matches
  epoch,name=matches[-1];p=run/'recbole_ckpt'/name
  sys.path.insert(0,str(CODE/'src'));import _compat,torch
  c=torch.load(p,map_location='cpu',weights_only=False)
  assert int(c['epoch'])==int(epoch)==manifest['best_epoch'] and c['config']['seed']==seed and c['config']['model']==model
  assert float(c['best_valid_score'])==manifest['best_valid_score']
  w=dict(backbone=model,checkpoint=name,bytes=p.stat().st_size,sha256=sha(p),local_path=str(p));weights.append(w)
  dest=download/'weights'/model/name;dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():os.link(p,dest)
  assert sha(dest)==w['sha256'];downloads.append(dict(kind='weights',file=str(dest),sha256=w['sha256'],bytes=w['bytes']))
  top=run/'topk.csv';target=download/f'{model}-topk.csv.gz'
  if not target.exists():
   tmp=target.with_suffix('.writing.gz')
   with top.open('rb') as f,gzip.open(tmp,'wb') as g:shutil.copyfileobj(f,g)
   tmp.replace(target)
  h=hashlib.sha256()
  with gzip.open(target,'rb') as f:
   for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
  assert h.hexdigest()==sha(top)
  with top.open(newline='') as f:
   reader=csv.reader(f);assert next(reader)==['user_id','rank','item_id'];count=0
   for user,rank,item in reader:assert int(rank)==count%50+1;count+=1
  assert count==123876*50
  downloads.append(dict(kind='top50',file=str(target),bytes=target.stat().st_size,sha256=sha(target),uncompressed_csv_sha256=h.hexdigest(),rows=count))
  checks[model]=dict(checkpoint_epoch=int(epoch),seed=seed,checkpoint_sha256=w['sha256'],restoration_log=matches[-1],top50_rows=count)
  table.append('| '+model+' | '+' | '.join(records[0][x] for x in ['recall@20','ndcg@20','arp@20','aplt@20','tail_recall@20','gini@20','coverage@20'])+' |')
 with (out/'metrics.csv').open('w',newline='') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 dump(out/'weights.json',weights);dump(out/'downloads.json',downloads);dump(out/'checkpoint-verification.json',checks)
 text=f'''# CDS & Vinyl · session E · seed {seed}

완료 {len(rows)}/2. 상태 시각 {now()}. seed 1 결과는 상위 폴더에 보존한다.

| 백본 | 상태 | 최적 epoch (0-based) | 검증 NDCG@20 | 소요 시간(초) |
|---|---|---:|---:|---:|
'''+ '\n'.join(states)+'''

## 최종 테스트 @20

| backbone | recall@20 | ndcg@20 | arp@20 | aplt@20 | tail_recall@20 | gini@20 | coverage@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
'''+ '\n'.join(table)+f'''

## 조건과 보존

uniform_prune × BPR·LightGCN, 편집과 학습 seed {seed}. seed별 편집은 원본 yeji 코드로 1회 생성해 두 백본이 공유한다. 원본 train 1,305,012행, 요청 65,251건, 실제 {edit['n_edits_actual']}건 제거, 편집 후 {edit['n_train_after']}행. 원본 valid/test/item_stats/meta와 입력 해시는 seed 1과 동일하며 분할을 새로 만들지 않는다.

첨부 CoSeRec 고정 run_backbone.py/evaluate.py와 YAML을 공통 사용한다. CPU, 최대300 epochs, eval_step5, stopping_step4, 검증 NDCG@20 모델 선택, Top50, 최종 K10/20/50. 배치 train2048/eval4096, embedding64, lr0.001, LightGCN2 layers, CPU threads4. seed 이외 설정을 바꾸지 않는다. 각 run은 처음부터 시작하며 재개 어댑터를 적용하지 않는다. 실패 시 자동 재시작하지 않고 큐를 멈춘다.

metrics.csv는 완료된 테스트 CSV의 전체 지표 숫자 문자열을 원래 정밀도로 보관한다. 아직 미완료인 결과·가중치·Top50은 누락 상태이며 최종 결과로 집계하지 않는다. weights.json은 backbone/checkpoint/bytes/sha256/local_path 키의 배열이다. 실제 Top50에 사용한 최적 .pth를 로그·manifest·체크포인트와 대조한다. 별도 다운로드 위치는 downloads.json과 {download}이다. 원본 .pth/topk.csv는 runs에 유지한다. gzip -dk <backbone>-topk.csv.gz 로 복원한다. 현재 파일 크기 거부가 없어 분할하지 않았다.

실행 상태·명령행·heartbeat는 training-status.json, 실제 로그는 logs에 있다. 세부 코드 출처와 소스 해시는 provenance.json, 원본 프로토콜은 protocol에 보관했다. Git checkout이 없어 youngmin 브랜치에 커밋/푸시한 결과는 아니다.
'''
 (out/'README.md').write_text(text)
 (out/'SHA256SUMS').write_text('\n'.join(sha(p)+'  '+str(p.relative_to(out)) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='SHA256SUMS')+'\n')
 target=download/f'session_E_seed_{seed}_results.zip';tmp=target.with_suffix('.writing.zip')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.rglob('*'):
   if p.is_file():z.write(p,p.relative_to(ROOT.parent))
 with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
 tmp.replace(target)
 dump(download/'zip-sha256.json',dict(file=str(target),sha256=sha(target),bytes=target.stat().st_size))
def save(s):s['updated_at']=now();dump(STATE,s)
def main():
 lock=(B/'seeds-2-3.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not STATE.exists(),'Existing state found: inspect, do not overwrite or restart.'
 s=dict(task='E',method='uniform_prune',seeds=[2,3],planned_new_runs=4,reused_runs=0,state='preparing',runner_pid=os.getpid(),runs={f'{m}-s{k}':dict(seed=k,backbone=m,state='pending') for k in [2,3] for m in ['BPR','LightGCN']})
 save(s);print('Assigned E: uniform_prune x BPR, LightGCN x seeds 2,3; new=4 reuse=0',flush=True)
 for name,info in read(B/'data-audit.json').items():assert sha(DATA/name)==info['sha256'],name
 intervention=next(B.glob('inputs_Benchmark*/**/src/interventions/uniform_prune.py'))
 for seed in [2,3]:
  src=B/'interventions'/f'uniform_prune-s{seed}';assert not src.exists()
  cmd=[PYTHON,str(intervention),'--data',str(DATA),'--out',str(src),'--budget_frac','0.05','--seed',str(seed)]
  with (B/'logs'/f'intervene-uniform_prune-s{seed}.log').open('w') as log:
   log.write(json.dumps(cmd)+'\n');log.flush();subprocess.run(cmd,cwd=intervention.parents[2],env=ENV,stdout=log,stderr=subprocess.STDOUT,check=True)
  manifest=read(src/'manifest.json');assert manifest['n_edits_actual']==65251 and manifest['n_train_after']==1239761
  manifest.update(seed=seed,train_edited_sha256=sha(src/'train_edited.csv'),source_branch='yeji',budget_frac=.05)
  dump(src/'manifest.json',manifest)
  for model in ['BPR','LightGCN']:
   run=runpath(seed,model);run.mkdir(parents=True,exist_ok=False);os.link(src/'train_edited.csv',run/'train_edited.csv');shutil.copy2(src/'manifest.json',run/'manifest.json')
  package(seed,s)
 s['state']='running';save(s)
 for seed in [2,3]:
  for model in ['BPR','LightGCN']:
   e=s['runs'][f'{model}-s{seed}'];run=runpath(seed,model);e.update(started_at=now(),run_dir=str(run));start=time.monotonic()
   train=[PYTHON,str(CODE/'src/run_backbone.py'),'--data',str(DATA),'--run',str(run),'--backbone',model,'--config',str(CODE/'config'/f'{model.lower()}.yaml'),'--seed',str(seed),'--device','cpu','--epochs','300','--eval_step','5','--stopping_step','4','--topk','50']
   result=B/'results'/f'uniform_prune-5pct-{model}-s{seed}.csv'
   evaluate=[PYTHON,str(CODE/'src/evaluate.py'),'--data',str(DATA),'--run',str(run),'--results',str(result),'--ks','10','20','50']
   for stage,cmd,suffix in [('training_and_export',train,'.log'),('test_evaluation',evaluate,'-evaluate.log')]:
    log=B/'logs'/f'{model}-s{seed}{suffix}';e.update(state=stage,command=cmd,log=str(log));save(s)
    with log.open('a') as f:
     f.write(now()+'\n'+json.dumps(cmd)+'\n');f.flush();child=subprocess.Popen(cmd,cwd=CODE,env=ENV,stdout=f,stderr=subprocess.STDOUT);e['pid']=child.pid;save(s);package(seed,s)
     while child.poll() is None:e['heartbeat_at']=now();save(s);time.sleep(10)
     rc=child.returncode;f.write(f'\n{now()} exit_code={rc}\n')
    e[stage+'_exit_code']=rc
    if rc:
     e.update(state='failed_'+stage,finished_at=now(),elapsed_seconds=time.monotonic()-start);s['state']='failed';save(s);package(seed,s);return
   assert result.exists() and (run/'topk.csv').exists()
   e.update(state='completed',finished_at=now(),elapsed_seconds=time.monotonic()-start,test_csv=str(result));save(s);package(seed,s)
 s.update(state='completed',finished_at=now());save(s)
 for seed in [2,3]:package(seed,s)
if __name__=='__main__':
 if '--package' in sys.argv:
  s=read(STATE)
  for seed in [2,3]:package(seed,s)
 else:
  try:main()
  except BaseException:
   traceback.print_exc()
   if STATE.exists():
    s=read(STATE);s.update(state='failed_or_interrupted',error=traceback.format_exc());save(s)
   raise
