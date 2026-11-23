"""Build the requested session_D delivery; watch only, never train or evaluate."""
import sys,os,json,csv,re,hashlib,shutil,gzip,zipfile,time,datetime,traceback
from pathlib import Path
R=Path('/workspace/repeat_add_D');O=Path('/workspace/experiments/amazon_cds_and_vinyl/results/session_D');DL=Path('/workspace/downloads')
sys.path.insert(0,str(R/'coserec/method_coserec/src'))
import _compat,torch

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def put(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def live(pid):
 try:return any(x in Path(f'/proc/{pid}/cmdline').read_text() for x in ['run_backbone.py','src/evaluate.py'])
 except (OSError,TypeError):return False
def build():
 O.mkdir(parents=True,exist_ok=True);DL.mkdir(exist_ok=True)
 for n in ['manifests','logs','verification']: (O/n).mkdir(exist_ok=True)
 s=json.loads((R/'training-status.json').read_text());s['collected_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
 active=live(s.get('active_child_pid'));s['active_pipeline_process_verified']=active
 for m,e in s['runs'].items():
  if e['state']=='training' and not active:
   e['state']='interrupted';e['collection_note']='Training process absent at collection; source status was stale. No completion claimed.'
 (O/'training-status.json').write_text(json.dumps(s,indent=2,ensure_ascii=False)+'\n')
 for p in (R/'logs').glob('*.log'):shutil.copyfile(p,O/'logs'/p.name)
 for name in ['queue.log','continuation.log']:
  if (R/name).exists():shutil.copyfile(R/name,O/'logs'/name)
 for p in (R/'coserec/method_coserec/log').rglob('*.log'):
  dst=O/'logs/recbole'/p.relative_to(R/'coserec/method_coserec/log');dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
 shutil.copyfile(R/'cds/amazon_cds_and_vinyl/meta.json',O/'data-meta.json')
 audit=json.loads((R/'input_audit.json').read_text());datahash={n:sha(R/'cds/amazon_cds_and_vinyl'/n) for n in audit}
 assert all(datahash[n]==v['sha256'] for n,v in audit.items())
 put(O/'data-sha256.json',datahash)
 for n in ['provenance.json','reuse_audit.json','input_audit.json','data_integrity.json','environment.txt','recovery-policy.json','resume-wrapper-check.log','interruption-events.jsonl']:
  if (R/n).exists():shutil.copyfile(R/n,O/n)
 edited=[];weights=[];rows=[];fieldnames=None;summary=[];missing=[];downloads=[];verification=[]
 for m,e in s['runs'].items():
  run=R/'runs'/f'repeat_add-5pct-{m}-s1';manifest=run/'manifest.json';log=(R/'logs'/f'{m}.log').read_text() if (R/'logs'/f'{m}.log').exists() else ''
  if manifest.exists():shutil.copyfile(manifest,O/'manifests'/f'{m}.json')
  if (run/'train_edited.csv').exists():
   h=sha(run/'train_edited.csv');assert h==s['edited_train_sha256'];edited.append({'backbone':m,'local_path':str(run/'train_edited.csv'),'bytes':(run/'train_edited.csv').stat().st_size,'sha256':h})
  else:missing.append(f'{m}: edited train 없음')
  epochs=re.findall(r'epoch (\d+) training \[time: ([\d.]+)s',log)
  validations=re.findall(r'epoch (\d+) evaluating \[time: ([\d.]+)s, valid_score: ([\d.]+)',log)
  seconds=sum(float(t) for _,t in epochs)+sum(float(t) for _,t,_ in validations)
  start=datetime.datetime.fromisoformat(e['started_utc']) if e.get('started_utc') else None
  end=datetime.datetime.fromisoformat(e['finished_utc']) if e.get('finished_utc') else None
  wall=(end-start).total_seconds() if start and end else None
  time_text=f'{wall/3600:.2f}시간 (학습·추천·평가)' if wall is not None else f'로그상 학습·검증 {seconds/3600:.2f}시간; 진행 중' if active else f'로그상 학습·검증 {seconds/3600:.2f}시간; 중단'
  if e['state']!='completed':
   best=max(validations,key=lambda x:float(x[2])) if validations else None
   summary.append((m,e['state'],None,best[0] if best else '—',best[2] if best else '—',time_text))
   missing.append(f'{m}: 최종 테스트 CSV, 최종 topk.csv, Top-50에 실제 사용된 최종 가중치 정보 없음 ({e["state"]}); 현재 최적 체크포인트는 최종 결과로 집계하지 않음.')
   continue
  result=R/'results'/f'{m}_test.csv'
  with result.open(newline='') as f:
   rd=csv.DictReader(f);names=rd.fieldnames;rs=list(rd)
  assert len(rs)==1
  if fieldnames is None:fieldnames=names
  assert names==fieldnames
  row=rs[0];rows.append(row)
  man=json.loads(manifest.read_text());matches=re.findall(r'restored the best validation epoch \((\d+)\) from ([^\n]+\.pth)',log)
  assert matches,f'No restoration log for {m}'
  epoch,filename=matches[-1];pth=run/'recbole_ckpt'/filename
  ck=torch.load(pth,map_location='cpu',weights_only=False)
  assert int(epoch)==ck['epoch']==man['best_epoch']
  assert float(ck['best_valid_score'])==float(man['best_valid_score'])
  assert f'top-50 lists for 123876 users -> {run}/topk.csv' in log
  assert e['training_exit_code']==e['evaluation_exit_code']==0
  for key,p in [('manifest.json',manifest),('topk.csv',run/'topk.csv'),(f'{m}_test.csv',result)]:assert sha(p)==e['artifacts_sha256'][key]
  dest=DL/f'CDS_repeat_add_D_{m}_best.pth'
  if not dest.exists():os.link(pth,dest)
  assert sha(dest)==sha(pth)
  weights.append({'backbone':m,'checkpoint':pth.name,'bytes':pth.stat().st_size,'sha256':sha(pth),'local_path':str(pth)})
  verification.append({'backbone':m,'checkpoint':str(pth),'checkpoint_epoch':ck['epoch'],'manifest_best_epoch':man['best_epoch'],'best_valid_score':ck['best_valid_score'],'restoration_log':matches[-1],'topk_sha256':sha(run/'topk.csv'),'download_checkpoint':str(dest),'settings':{k:str(ck['config'][k]) for k in ['seed','epochs','eval_step','stopping_step','valid_metric','train_batch_size','eval_batch_size','device','benchmark_filename']}})
  top=DL/f'CDS_repeat_add_D_{m}_topk.csv.gz'
  if not top.exists():
   tmp=top.with_suffix('.tmp')
   with (run/'topk.csv').open('rb') as src,tmp.open('wb') as raw:
    with gzip.GzipFile(filename='',mode='wb',compresslevel=3,fileobj=raw,mtime=0) as gz:shutil.copyfileobj(src,gz,4*1024*1024)
   tmp.replace(top)
  downloads += [{'backbone':m,'kind':'checkpoint','path':str(dest),'bytes':dest.stat().st_size,'sha256':sha(dest)},{'backbone':m,'kind':'topk_gzip','path':str(top),'bytes':top.stat().st_size,'sha256':sha(top),'uncompressed_sha256':sha(run/'topk.csv'),'uncompressed_local_path':str(run/'topk.csv')}]
  summary.append((m,'completed',row,str(man['best_epoch']),str(man['best_valid_score']),time_text))
 put(O/'weights.json',weights);put(O/'edited-train-sha256.json',edited);put(O/'verification/checkpoints.json',verification);put(O/'downloads.json',downloads)
 with (O/'metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fieldnames or ['backbone']);w.writeheader();w.writerows(rows)
 lines=['# CDS & Vinyl · session_D · repeat_add','',f'수집 시각(UTC): {s["collected_utc"]}', '', '## 실행 상태 및 테스트 @20','', '| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 | 최적 epoch (0-based) | 검증 NDCG@20 | 소요 시간 |','|---|---|---|---|---|---|---|---|---|---|---|---|']
 for m,state,row,epoch,valid,tt in summary:
  vals=[f'{float(row[k]):.8f}' if row else '—' for k in ['recall@20','ndcg@20','arp@20','aplt@20','tail_recall@20','gini@20','coverage@20']]
  lines.append('| '+' | '.join([m,state,*vals,epoch,valid,tt])+' |')
 lines+=['','표는 표시용으로 반올림했습니다. `metrics.csv`는 완료된 백본의 K=10·20·50 전체 컬럼과 원본 CSV 수치 문자열을 그대로 모았습니다. epoch는 RecBole의 0-based 값입니다. 진행 중 검증값은 현재까지의 최적값이며 최종 테스트 결과가 아닙니다.','','## 실험 조건','','- 담당 D: repeat_add × BPR, LightGCN. 두 백본 순차 실행; 편집 파일 1개 공유. 신규 2건, 재사용 0건.','- 원본 train 1,305,012행; 요청 예산 5%=65,251건; 실제 추가 65,251건; 편집 후 1,370,263행; 제거 0건.','- 윤지 첨부 `src/intervene.py --method repeat_add --budget_frac 0.05 --seed 1` 사용.','- CPU, seed 1, 최대 300 epochs, eval_step=5, stopping_step=4, 검증 NDCG@20 기준 선택.','- 첨부 CoSeRec의 run_backbone.py/evaluate.py 및 백본 YAML 공통 사용; train_batch_size=2048, eval_batch_size=4096; topk=50; 최종 ks=10,20,50. 배치·분할·검증 축소 없음.','- valid/test/item_stats/meta는 원본 그대로이며 파일 해시 재검증 완료. 편집 train은 백본별 실제 사용 경로와 SHA-256을 기록.','- 소스 커밋은 첨부 sources.json의 선언값이며 ZIP에 Git 메타데이터가 없어 Git 객체 수준 대조는 불가. 소스 파일 해시는 provenance.json 참조.','','## 가중치와 Top-50 다운로드','','`weights.json`은 JSON 배열이며 키는 backbone, checkpoint, bytes, sha256, local_path입니다. 최종 Top-50 생성 시 실제 복원한 파일명·epoch를 로그, 체크포인트 내부 값, manifest와 대조했습니다. 검증 증거는 verification/checkpoints.json에 있습니다.']
 for w in weights:lines.append(f'- {w["backbone"]} 최종 가중치 원본: `{w["local_path"]}` ({w["bytes"]:,} bytes). 별도 다운로드: `/workspace/downloads/CDS_repeat_add_D_{w["backbone"]}_best.pth`.')
 for x in downloads:
  if x['kind']=='topk_gzip':lines.append(f'- {x["backbone"]} Top-50: `{x["path"]}`. 복원: `gzip -dc CDS_repeat_add_D_{x["backbone"]}_topk.csv.gz > topk.csv`. 원본: `{x["uncompressed_local_path"]}`.')
 lines+=['','가중치와 Top-50 실제 파일은 결과 ZIP 외부에 별도 보존합니다. 다운로드 무결성은 downloads.json을 사용하세요. 현재 파일 저장에서 용량 제한은 발생하지 않아 분할하지 않았습니다.','','## 중단 이력·누락 및 진행 중 처리','','- LightGCN 1차 실행은 epoch 23까지 학습 후 중단; 원인 미확정. 로그는 logs/LightGCN_attempt1_interrupted.log, 체크포인트는 `/workspace/repeat_add_D/interrupted_attempts/LightGCN_attempt1/recbole_ckpt/`에 보존. 이 실행을 완료로 집계하지 않습니다.','- LightGCN 2차는 epoch 0부터 동일 설정으로 재실행. 학습 중에는 프로세스를 유지하고 추가 학습을 기동하지 않습니다.','- 진행 중 실행의 manifest는 아직 편집 단계 정보만 포함할 수 있습니다. 최종 학습 manifest와 최종 가중치 정보는 성공적인 추천 생성·평가 후 추가됩니다.']
 lines.extend('- '+x for x in missing)
 if not missing:lines.append('- 완료된 실험의 요청 파일 누락 없음.')
 lines+=['','## 폴더 및 자동 갱신','','결과 폴더: `experiments/amazon_cds_and_vinyl/results/session_D/`. 이 환경에는 youngmin Git 체크아웃과 Baby Products session_D 원본 폴더가 제공되지 않아, 요청한 파일명·배열 키·폴더 구조에 맞춰 작성했습니다. Git 브랜치 커밋/푸시는 수행하지 않았습니다.','','진행 중 상태는 수집 시점 스냅샷입니다. `collect_session_D.py --watch` 수집기가 실행 상태 변화를 감시해 완료·실패·중단 시 폴더와 `/workspace/downloads/CDS_repeat_add_session_D.zip`을 갱신합니다. 환경이 종료되면 수집기 역시 중단될 수 있습니다. 재수집 명령: `/workspace/repeat_add_D/venv/bin/python /workspace/repeat_add_D/collect_session_D.py`.']
 (O/'README.md').write_text('\n'.join(lines)+'\n')
 
 for name in ['resume_backbone.py','supervise_D.py']:
  if (R/name).exists():shutil.copyfile(R/name,O/name)
 for name in ['resume-restoration.json','resume-progress.json']:
  p=R/'runs/repeat_add-5pct-LightGCN-s1'/name
  if p.exists():shutil.copyfile(p,O/'verification'/name)
 if (R/'recovery-policy.json').exists():
  with (O/'README.md').open('a') as f:f.write('\n## 사용자 추가 지시에 따른 중단 복구\n\n현재 실행은 유지합니다. 이후 중단 시 supervise_D.py가 저장된 모델·옵티마이저·조기종료 상태에서 resume_backbone.py로 재개합니다. 이는 미완료를 처음부터 실행하는 원래 프로토콜 기본값보다 사용자의 최신 “이어서 재개” 요청을 우선한 것입니다. 원본 체크포인트는 RNG가 없어 최초 재개 때 난수/loader가 seed 1로 다시 초기화됩니다. 이후 recovery_latest.pth에는 난수와 사용 가능한 loader generator 상태도 보존합니다. 최적 가중치와 최신 복구 가중치는 구분합니다. 학습·평가 설정과 원본 공통 소스는 변경하지 않습니다. 로컬 감시는 30초 간격이며 사용자 알림 자동화는 1시간 간격으로 중단·실패·완료를 확인합니다. 환경 전체가 종료되면 로컬 감시도 정지할 수 있고 즉시 알림은 보장되지 않습니다.\n')
 shutil.copyfile(Path(__file__),O/'collect_session_D.py')
 target=DL/'CDS_repeat_add_session_D.zip';tmp=target.with_suffix('.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
  for p in O.rglob('*'):
   if p.is_file():z.write(p,str(p.relative_to(Path('/workspace'))))
 tmp.replace(target)
 print('COLLECTED',s['collected_utc'],{m:e['state'] for m,e in s['runs'].items()},flush=True)
 return s
if __name__=='__main__':
 s=build()
 if '--watch' in sys.argv:
  prior=None; absent=0
  while True:
   src=json.loads((R/'training-status.json').read_text());running=live(src.get('active_child_pid'))
   signature=(json.dumps(src,sort_keys=True),running)
   if signature!=prior:
    if prior is not None:s=build()
    prior=signature
   if not running and all(e['state'] not in ['training','evaluating','pending'] for e in src['runs'].values()):break
   if not running and any(e['state'] in ['training','evaluating'] for e in src['runs'].values()):
    absent+=1
    if absent>=3:build();break
   else:absent=0
   time.sleep(30)
