"""Materialize the requested session_G deliverables; never train or score models."""
import ast,csv,json,hashlib,shutil,sys,os,re,zipfile,time,gzip
from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
B=Path('/workspace/cds_G_retry');R=B/'runs/uniform_prune-5pct-SASRec-s1';D=Path('/workspace/inputs/CDs_and_Vinyl_benchmark_data/amazon_cds_and_vinyl')
ROOT=Path('/workspace');OUT=ROOT/'experiments/amazon_cds_and_vinyl/results/session_G';DOWNLOAD=ROOT/'downloads/session_G';OUT.mkdir(parents=True,exist_ok=True);DOWNLOAD.mkdir(parents=True,exist_ok=True)
for n in ['manifests','logs','provenance']:(OUT/n).mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
def js(p,v):
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n');tmp.replace(p)
def live(pid,token):
 if not pid:return False
 p=Path(f'/proc/{pid}/cmdline')
 try:return token in p.read_bytes().decode(errors='replace')
 except FileNotFoundError:return False
def inspect_checkpoint(p):
 sys.path.insert(0,str(B/'code/method_coserec/src'))
 import _compat,torch
 c=torch.load(p,map_location='cpu',weights_only=False)
 return {'epoch_zero_based':int(c['epoch']),'best_valid_score':float(c['best_valid_score']),'cur_step':int(c['cur_step']),'rng_present':'rng' in c,'optimizer_present':'optimizer' in c}
def stable_copy(source,target):
 before=source.stat();tmp=target.with_suffix(target.suffix+'.tmp');shutil.copy2(source,tmp);after=source.stat()
 assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Checkpoint changed during snapshot; retry packaging.'
 assert sha(source)==sha(tmp),'Copy checksum mismatch'
 tmp.replace(target)
def duration(s):
 return f'{int(s//3600)}시간 {int(s%3600//60)}분 {s%60:.2f}초'
status=json.loads((B/'training-status.json').read_text());status['training_process_alive']=live(status.get('training_pid'),'resume_backbone.py');status['controller_process_alive']=live(status.get('controller_pid'),'resume_controller.py')
if status['state'] in ['training','resuming'] and not status['training_process_alive']:status['state']='interrupted';status['packaging_note']='Recorded running state was stale; no matching live process.'
status['packaged_at_utc']=datetime.now(timezone.utc).isoformat()
final_csv=B/'results/uniform_prune-5pct-SASRec-s1.csv';topk=R/'topk.csv';complete=status['state']=='completed' and final_csv.exists() and topk.exists()
status.update(final_test_csv_available=complete,topk_available=topk.exists());js(OUT/'training-status.json',status)
shutil.copy2(R/'manifest.json',OUT/'manifests/SASRec.json');manifest=json.loads((R/'manifest.json').read_text())
# Include the complete source logs and statuses from unsuccessful attempts, preserving history.
for p in (B/'logs').iterdir():
 if p.is_file():shutil.copy2(p,OUT/'logs'/p.name)
shutil.copy2(B/'logs/training.log',OUT/'logs/SASRec.log')
if (B/'logs/evaluation.log').exists():shutil.copy2(B/'logs/evaluation.log',OUT/'logs/SASRec-evaluate.log')
for p in (Path('/workspace/cds_G/logs')).iterdir():
 if p.is_file():shutil.copy2(p,OUT/'logs'/('attempt_001-'+p.name))
shutil.copy2(Path('/workspace/cds_G/training-status.json'),OUT/'logs/attempt_001-training-status.json')
for p in (B/'recovery').glob('session_*/*.json'):
 shutil.copy2(p,OUT/'logs'/(p.parent.name+'-'+p.name))
shutil.copy2(D/'meta.json',OUT/'data-meta.json')
audit=json.loads((B/'input_audit.json').read_text());data_hashes={n:sha(D/n) for n,v in audit.items() if isinstance(v,dict)}
assert all(data_hashes[n]==v['sha256'] for n,v in audit.items() if isinstance(v,dict))
js(OUT/'data-sha256.json',data_hashes)
edited_hash=sha(R/'train_edited.csv');assert edited_hash==status['train_edited_sha256']
js(OUT/'edited-train-sha256.json',{'SASRec':{'file':'train_edited.csv','local_path':str(R/'train_edited.csv'),'bytes':(R/'train_edited.csv').stat().st_size,'sha256':edited_hash,'n_train_before':1305012,'n_train_after':1239761,'budget_requested':65251,'n_edits_actual':65251}})
for n in ['input_audit.json','reuse_audit.json','intervention-audit.json','provenance.json','sequence_provenance.json','sequence_compatibility.patch','runtime-packages.txt','interruption_report.json','monitoring.json']:
 p=B/n
 if p.exists():shutil.copy2(p,OUT/'provenance'/n)
for p in (B/'checks').glob('*.json'):shutil.copy2(p,OUT/'provenance'/p.name)
for n in ['resume_backbone.py','resume_controller.py','ensure_running.py','build_session_G.py']:
 shutil.copy2(B/n,OUT/'provenance'/n)
# Empty metrics contain headers only until an actual final test evaluation exists.
eval_ast=ast.parse((B/'code/method_coserec/src/evaluate.py').read_text())
columns=next(ast.literal_eval(n.value) for n in eval_ast.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MANIFEST_COLUMNS' for t in n.targets))
metric_names=['recall','ndcg','arp','aplt','tail_recall','tail_recall_support','gini','coverage']
headers=list(columns)+[f'{n}@{k}' for k in [10,20,50] for n in metric_names]+['data_dir','run_dir']
row=None
if complete:
 with final_csv.open(newline='') as f:
  reader=csv.DictReader(f);rows=list(reader)
 assert len(rows)==1 and rows[0]['backbone']=='SASRec' and rows[0]['method']=='uniform_prune'
 assert all(f'{n}@{k}' in rows[0] for k in [10,20,50] for n in metric_names)
 row=rows[0];shutil.copy2(final_csv,OUT/'metrics.csv') # byte-preserving original precision
else:
 with (OUT/'metrics.csv').open('w',newline='') as f:csv.writer(f).writerow(headers)
log=(B/'logs/training.log').read_text(errors='replace');checkpoint=R/'recbole_ckpt/SASRec-resumed-best.pth'
if complete:
 restored=re.findall(r'restored the best validation epoch \((\d+)\) from (.+\.pth)',log)
 assert restored,'No evidence of the checkpoint used for top-50 export'
 epoch,filename=restored[-1];checkpoint=R/'recbole_ckpt'/filename
 assert int(epoch)==int(manifest['best_epoch'])
assert checkpoint.exists()
checkpoint_hash=sha(checkpoint)
# Candidate snapshots never populate weights.json until actual top-50 export is verified.
if complete:download_weight=DOWNLOAD/checkpoint.name
else:download_weight=DOWNLOAD/f'SASRec-provisional-{checkpoint_hash[:12]}.pth'
if not download_weight.exists() or sha(download_weight)!=checkpoint_hash:stable_copy(checkpoint,download_weight)
cpinfo=inspect_checkpoint(download_weight)
if complete:
 assert cpinfo['epoch_zero_based']==manifest['best_epoch'] and cpinfo['best_valid_score']==manifest['best_valid_score']
 assert checkpoint_hash==sha(download_weight)
weight={'backbone':'SASRec','checkpoint':download_weight.name,'bytes':download_weight.stat().st_size,'sha256':checkpoint_hash,'local_path':str(download_weight)}
js(OUT/'weights.json',[weight] if complete else [])
js(OUT/'provisional-weights.json',[] if complete else [weight])
js(OUT/'checkpoint-verification.json',{'final_top50_checkpoint_verified':complete,'source_checkpoint':str(checkpoint),'snapshot':weight,'checkpoint_metadata':cpinfo,'top50_restore_log_evidence':restored[-1] if complete else None})
downloads=[dict(weight,role='final_top50_weights' if complete else 'provisional_best_validation_weights_NOT_used_for_top50')]
if complete:
 masks={};total=0
 with topk.open(newline='') as f:
  for r in csv.DictReader(f):
   rank=int(r['rank']);assert 1<=rank<=50
   mask=masks.get(r['user_id'],0);bit=1<<(rank-1);assert not mask&bit
   masks[r['user_id']]=mask|bit;total+=1
 assert total==123876*50 and len(masks)==123876 and all(v==(1<<50)-1 for v in masks.values())
 target=DOWNLOAD/'SASRec-topk.csv'
 if not target.exists():os.link(topk,target)
 assert sha(target)==sha(topk)
 downloads.append({'file':target.name,'role':'final_top50','bytes':target.stat().st_size,'sha256':sha(target),'local_path':str(target),'rows':total,'users':len(masks)})
js(OUT/'downloads.json',downloads)
train_seconds=sum(float(x) for x in re.findall(r'epoch \d+ training \[time: ([\d.]+)s',log));valid_seconds=sum(float(x) for x in re.findall(r'epoch \d+ evaluating \[time: ([\d.]+)s',log))
start=datetime.fromisoformat(status['started_utc']);end=datetime.fromisoformat(status['finished_utc']) if status.get('finished_utc') else datetime.now(timezone.utc)
wall=(end-start).total_seconds()
js(OUT/'timing.json',{'recorded_completed_training_seconds_including_recomputed_epochs':train_seconds,'recorded_validation_seconds':valid_seconds,'recorded_active_seconds_lower_bound':train_seconds+valid_seconds,'wall_seconds_including_interruptions':wall,'note':'Completed logged epochs and validation only; partial interrupted/current epochs and preprocessing/export/evaluation overhead excluded from active lower bound.'})
state_ko={'completed':'완료','training':'진행 중','resuming':'재개 준비 중','interrupted':'중단','failed_training':'학습 실패','failed_evaluation':'평가 실패','controller_error':'실행 큐 오류','evaluating':'최종 평가 중'}.get(status['state'],status['state'])
metric_cols=['recall','ndcg','arp','aplt','gini','coverage','tail_recall']
values=[row[f'{n}@20'] for n in metric_cols] if complete else ['—']*len(metric_cols)
table='| SASRec | '+state_ko+' | '+' | '.join(values)+' |'
now_local=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
readme=f'''# CDS & Vinyl — 담당 G: uniform_prune × SASRec

작성 시각: {now_local} (한국시간). 상태: **{state_ko}**. 완료된 백본: {1 if complete else 0}/1.

이 폴더는 `experiments/amazon_cds_and_vinyl/results/session_G/`에 복사해 youngmin 브랜치에 통합할 수 있는 결과 묶음입니다. 현재 환경에는 Git 저장소/원격 및 Baby Products `session_D` 실파일이 없어 해당 브랜치에 커밋하지 않았으며, 요청한 파일 규격을 따랐습니다.

## 최종 테스트 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Gini@20 | Coverage@20 | Tail Recall@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{table}

`metrics.csv`에는 완료된 최종 테스트만 기록합니다. {'원본 최종 CSV를 바이트 단위로 복사해 K=10·20·50의 전체 지표와 원래 정밀도를 유지했습니다.' if complete else '아직 최종 테스트 평가가 없어 헤더만 있으며 데이터 행은 0개입니다. 검증 점수를 테스트 지표로 대체하지 않았습니다.'}

## 모델 선택과 소요 시간

| 백본 | {'Top-50에 실제 사용한 최적 epoch' if complete else '현재 검증 최적 epoch (잠정)'} | 검증 NDCG@20 | 완료한 epoch 수 |
|---|---:|---:|---:|
| SASRec | {cpinfo['epoch_zero_based']} (0부터 시작; 실제 {cpinfo['epoch_zero_based']+1}번째) | {cpinfo['best_valid_score']} | {status.get('epochs_completed','미확인')} |

- 누적 완료 학습 로그 시간: {duration(train_seconds)}. 재계산된 epoch를 포함합니다.
- 누적 검증 로그 시간: {duration(valid_seconds)}.
- 관측된 누적 학습·검증 시간 하한: {duration(train_seconds+valid_seconds)}. 중단·진행 중 epoch와 전처리/추천/최종 평가 시간은 제외됩니다.
- 최초 학습 시작부터 {'완료' if complete else '현재'}까지 경과: {duration(wall)}. 환경 중단 대기 시간을 포함하며 실제 계산 시간과 다릅니다.
- 원시 로그와 `timing.json`을 함께 보관합니다. 원시 학습 로그의 시각은 실행 환경의 UTC+8이며 README 작성 시각은 한국시간(UTC+9)입니다. 조기 종료와 최대 epoch가 충족되기 전까지 잠정 결과는 최종 결과가 아닙니다.

## 고정 조건과 재개 이력

- 담당 G만 실행: `uniform_prune × SASRec`, CPU, seed 1, 원본 train 1,305,012행.
- yeji `src/interventions/uniform_prune.py --budget_frac 0.05 --seed 1`: 요청/실제 삭제 모두 65,251건, 편집 후 1,239,761행. 기존 편집 파일을 재사용했습니다.
- 원본 train/valid/test/item_stats/meta 해시는 재확인했습니다. 평가 분할 및 원본 인기도 통계 유지.
- 첨부 CoSeRec `run_backbone.py`, `evaluate.py`, `config/sasrec.yaml` 유지. 최대 300 epochs, eval_step=5, stopping_step=4, 검증 NDCG@20 모델 선택, topk=50, 최종 K=10·20·50.
- train_batch_size=2048, eval_batch_size=4096, max history=50. 배치·데이터·검증 설정 축소 없음.
- 최초 시도는 6명의 train 기록 전체 삭제로 테스트 시퀀스가 누락되어 학습 전 실패했습니다. 사용자 승인으로 `sequences.py`만 yeji 파일로 교체했고, validation-only 기록으로 이들의 테스트 입력을 만들었습니다. validation 기록을 학습 예제로 추가하지 않았습니다. 기존 학습·검증 시퀀스는 동일하며 전체 테스트 123,876명이 유지됩니다.
- 환경 중단 후 첫 재개는 epoch 9 체크포인트에서 epoch 10부터 진행했습니다. 기존 RNG 미저장으로 연속 실행과 난수 경로가 달라질 수 있습니다. 이 이력은 삭제하지 않았습니다.
- 이후 복구 파일에는 모델·옵티마이저·조기 종료·Python/NumPy/Torch/loader RNG 상태를 포함합니다. 두 번째 재개는 epoch 19에서 epoch 20부터이며 RNG를 복원합니다. 상세 preflight/restored-state는 `logs/session_*`에 보관합니다.
- 프로토콜 선언 커밋: yeji `9a6af506111f0dec3421f71347b54ed6cbe58610`, CoSeRec `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`. ZIP에는 Git 이력이 없어 커밋 자체는 직접 검증할 수 없으며 실행 소스 해시는 `provenance/`에 보관합니다.

## 가중치와 추천 파일

{'`weights.json`은 실제 Top-50 생성에 사용한 최적 .pth의 메타데이터를 기록한 JSON 배열입니다. 로그의 복원 파일/epoch, manifest, 실제 .pth와 SHA-256을 대조했습니다.' if complete else '`weights.json`은 아직 실제 Top-50 생성에 사용한 최종 모델이 없어 빈 배열 []입니다. 현재 검증 최적 .pth는 별도 다운로드로 보존하고 `provisional-weights.json`에 기록했으며 최종 가중치로 표시하지 않습니다.'}

- 가중치 다운로드 파일: `{download_weight}`
- 원본 가중치 보관 위치: `{checkpoint}`
- 복구용 체크포인트: `{B/'recovery/latest.pth'}` (최적 모델과 별개).
- {'Top-50 다운로드 파일: `'+str(DOWNLOAD/'SASRec-topk.csv')+'`' if complete else '아직 `topk.csv`가 생성되지 않았습니다.'}
- `downloads.json`에 별도 다운로드의 경로·bytes·SHA-256을 보관합니다. 실제 .pth와 topk.csv는 결과 폴더 ZIP에 포함하지 않습니다. 현재 분할은 필요하지 않습니다. 결과 ZIP은 저장소 루트에서 `unzip session_G_results.zip`으로 풀면 요청 경로가 복원됩니다.

## 파일 구성 및 누락

- `README.md`, `metrics.csv`, `manifests/SASRec.json`, `logs/`, `training-status.json`.
- `data-meta.json`, `data-sha256.json`, `edited-train-sha256.json`, `weights.json`.
- 추가 검증 자료: `provisional-weights.json`, `checkpoint-verification.json`, `downloads.json`, `timing.json`, `provenance/`.
- {'필수 최종 테스트 CSV와 topk.csv가 모두 확인되었습니다.' if complete else '미생성: 최종 테스트 CSV의 데이터 행, 최종 topk.csv, 실제 Top-50용 최종 weights 항목. 미완료 상태로 보존했습니다.'}
- 이 결과 묶음에는 원본 데이터와 편집 train의 실물을 넣지 않고 해시와 경로를 보관합니다. 편집 train 원본은 `{R/'train_edited.csv'}`에 있습니다.
- 별도 자동화가 1시간마다 담당 G의 실제 프로세스와 상태를 확인하며, 중단을 감지하면 알리고 최신 상태에서 재개합니다. 실시간 이벤트 알림은 지원되지 않습니다.
- 학습/평가가 정상 종료되면 실행 큐가 `build_session_G.py`를 호출해 이 폴더와 ZIP을 갱신합니다. 환경이 다시 종료되면 자동 갱신도 멈추므로 마지막 상태와 체크포인트를 기준으로 확인해야 합니다.
'''
(OUT/'README.md').write_text(readme)
archive=DOWNLOAD/'session_G_results.zip';tmp=archive.with_suffix('.zip.tmp')
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(OUT.rglob('*')):
  if p.is_file():z.write(p,p.relative_to(ROOT))
with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
os.replace(tmp,archive)
js(DOWNLOAD/'session_G_results.zip.sha256.json',{'file':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive)})
print(json.dumps({'session_directory':str(OUT),'state':status['state'],'completed_backbones':int(complete),'weights_json_entries':int(complete),'archive':str(archive),'archive_bytes':archive.stat().st_size,'separate_downloads':downloads},indent=2,ensure_ascii=False))
