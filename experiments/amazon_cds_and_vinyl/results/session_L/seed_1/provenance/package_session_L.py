"""Package observed L results; never invent metrics or exported-weight provenance."""
from pathlib import Path
import csv,json,hashlib,shutil,re,zipfile,gzip,datetime,collections,os
R=Path('/workspace/experiment_L');W=Path('/workspace')
OUT=W/'experiments/amazon_cds_and_vinyl/results/session_L'
DL=W/'downloads/session_L';OUT.mkdir(parents=True,exist_ok=True);DL.mkdir(parents=True,exist_ok=True)
for n in ['manifests','logs','provenance']:(OUT/n).mkdir(exist_ok=True)
RUN=R/'runs/baseline-0-SASRec-s1';DATA=R/'inputs/CDs_and_Vinyl_benchmark_data/amazon_cds_and_vinyl'
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def copy(p,q):
 q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
def snapshot(p,q):
 if not q.exists() or sha(p)!=sha(q):
  tmp=q.with_suffix(q.suffix+'.tmp');shutil.copy2(p,tmp);tmp.replace(q)
 assert sha(p)==sha(q)
 return q
s=json.loads((R/'training-status.json').read_text());m=json.loads((RUN/'manifest.json').read_text())
completed=s.get('state')=='completed' and s.get('final_test_completed') is True
metrics=R/'results/baseline-0-SASRec-s1-test.csv';topk=RUN/'topk.csv'
if completed:assert metrics.exists() and topk.exists()
copy(R/'training-status.json',OUT/'training-status.json');copy(RUN/'manifest.json',OUT/'manifests/SASRec.json');copy(R/'manifest.json',OUT/'manifests/execution.json')
for p in (R/'logs').glob('*'):
 if p.is_file():copy(p,OUT/'logs'/p.name)
if (R/'driver.log').exists():copy(R/'driver.log',OUT/'logs/initial-driver.log')
for p in (R/'resume').glob('*.json'):copy(p,OUT/'provenance'/p.name)
for p in (R/'history').glob('*.json'):copy(p,OUT/'provenance'/p.name)
for n in ['source_sha256.json','reuse_audit.json','archive_result_inventory.json','baseline_verification.json','runtime-environment.txt','checkpoint-inspection.json']:
 if (R/n).exists():copy(R/n,OUT/'provenance'/n)
for p in [R/'run_assigned.py',R/'resume/resume_backbone.py',R/'resume/run_resumed.py',Path(__file__)]:
 if p.exists():copy(p,OUT/'provenance'/p.name)
protocol_dir=R/'inputs/youngmin_protocol_only/youngmin/experiments/baby_products'
protocol_files={}
for source in sorted(protocol_dir.iterdir()):
 if source.is_file():
  copy(source,OUT/'provenance/youngmin_protocol'/source.name)
  protocol_files[source.name]={'sha256':sha(source),'bytes':source.stat().st_size}
dump(OUT/'provenance/protocol-reference.json',{'archive':'youngmin_protocol_only.zip','files':protocol_files,'experiment_assignment':'L = baseline × SASRec','format_basis':'User-requested session_L layout and weights array schema; supplied README/run_experiments.py/apply_methods.py/sources.json as protocol reference','completion_rule':'Final test evaluation succeeded and topk.csv exists; checkpoint/PID alone is not completion.'})
copy(DATA/'meta.json',OUT/'data-meta.json')
audit=json.loads((R/'input_audit.json').read_text());hashes={}
for name,old in audit.items():
 p=DATA/name;digest=sha(p);assert digest==old['sha256'],name
 hashes[name]={'sha256':digest,'bytes':p.stat().st_size}
 if 'rows' in old:hashes[name]['rows']=old['rows']
dump(OUT/'data-sha256.json',hashes)
digest=sha(RUN/'train_edited.csv');assert digest==s['train_edited_sha256']
dump(OUT/'edited-train-sha256.json',{'SASRec':{'local_path':str(RUN/'train_edited.csv'),'sha256':digest,'bytes':(RUN/'train_edited.csv').stat().st_size,'n_train_before':1305012,'n_train_after':1305012,'budget_frac_requested':0.05,'budget_requested':65251,'n_edits_actual':0,'identical_to_original_train':digest==hashes['train.csv']['sha256']}})
manifest_cols=['run_name','method','direction','backbone','seed','budget_requested','n_edits_actual','n_train_before','n_train_after','epochs_configured','best_epoch','best_valid_score','max_item_list_length']
metric_cols=['n_users_ranked','n_users_with_truth']+[f'{metric}@{k}' for k in [10,20,50] for metric in ['recall','ndcg','arp','aplt','tail_recall','tail_recall_support','gini','coverage']]
rows=[]
if completed:
 with metrics.open(newline='') as f:
  reader=csv.DictReader(f);rows=list(reader)
 assert len(rows)==1 and rows[0]['backbone']=='SASRec'
 assert set(metric_cols)<=set(rows[0]),'Missing original metrics'
 copy(metrics,OUT/'metrics.csv') # Preserve original precision and text, byte-for-byte.
 assert sha(metrics)==sha(OUT/'metrics.csv')
else:
 with (OUT/'metrics.csv').open('w',newline='') as f:csv.writer(f).writerow(manifest_cols+metric_cols+['data_dir','run_dir'])
logs={p.name:p.read_text(errors='replace') for p in (R/'logs').glob('*.log')}
alltext='\n'.join(logs.values())
training_seconds=sum(float(t) for text in logs.values() for t in re.findall(r'epoch \d+ training \[time: ([\d.]+)s',text))
validation_seconds=sum(float(t) for text in logs.values() for t in re.findall(r'epoch \d+ evaluating \[time: ([\d.]+)s',text))
epochs=[int(t) for text in logs.values() for t in re.findall(r'epoch (\d+) training',text)]
last_epoch=max(epochs,default=None)
validations=[(int(ep),float(score)) for text in logs.values() for ep,score in re.findall(r'epoch (\d+) evaluating \[time: [\d.]+s, valid_score: ([\d.]+)',text)]
best_epoch,best_score=max(validations,key=lambda x:x[1]) if validations else (None,None)
if completed:best_epoch,best_score=m['best_epoch'],m['best_valid_score']
weights=[];download_files=[];missing=[];weight_label='없음: Top-50 생성 전'
inspection={}
# Only inspect locally generated checkpoints; supplied fixed source is unchanged.
import sys
sys.path.insert(0,str(R/'inputs/method-coserec_code_only/method_coserec/src'))
import _compat,torch
for p in (RUN/'recbole_ckpt').glob('*.pth'):
 c=torch.load(p,map_location='cpu',weights_only=False)
 inspection[p.name]={'epoch':int(c['epoch']),'best_valid_score':float(c['best_valid_score']),'cur_step':int(c['cur_step']),'rng_available':'resume_rng' in c,'bytes':p.stat().st_size,'sha256':sha(p),'local_path':str(p)}
 del c
export_info=None
if topk.exists():
 matches=re.findall(r'restored the best validation epoch \((\d+)\) from ([^\s]+\.pth)',alltext)
 assert matches,'Cannot establish checkpoint actually used for Top-50'
 exported_epoch,filename=matches[-1];p=RUN/'recbole_ckpt'/filename
 assert p.exists() and inspection[filename]['epoch']==int(exported_epoch)
 if completed:assert int(exported_epoch)==m['best_epoch']
 weights=[{'backbone':'SASRec','checkpoint':p.name,'bytes':p.stat().st_size,'sha256':sha(p),'local_path':str(p)}]
 saved=snapshot(p,DL/'SASRec-best.pth');download_files.append(saved)
 counts=collections.Counter();ranks=collections.defaultdict(int);total=0
 with topk.open(newline='') as f:
  reader=csv.DictReader(f);assert reader.fieldnames==['user_id','rank','item_id']
  for row in reader:
   rank=int(row['rank']);assert 1<=rank<=50
   counts[row['user_id']]+=1;ranks[row['user_id']]|=1<<(rank-1);total+=1
 assert len(counts)==123876 and total==123876*50 and all(n==50 for n in counts.values()) and all(n==(1<<50)-1 for n in ranks.values())
 gz=DL/'SASRec-topk.csv.gz'
 with topk.open('rb') as src,gz.open('wb') as out:
  with gzip.GzipFile(filename='topk.csv',mode='wb',fileobj=out,mtime=0) as dst:shutil.copyfileobj(src,dst)
 # Verify lossless compression against the actual exported CSV.
 h=hashlib.sha256()
 with gzip.open(gz,'rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 assert h.hexdigest()==sha(topk)
 download_files.append(gz);export_info={'csv_path':str(topk),'csv_sha256':sha(topk),'csv_bytes':topk.stat().st_size,'rows':total,'users':len(counts),'k':50,'checkpoint_used':weights[0],'compressed_path':str(gz),'compressed_sha256':sha(gz)}
 weight_label=f'epoch {exported_epoch}, `{saved}` (Top-50에 실제 사용)'
else:
 missing.append('최종 topk.csv: 아직 생성되지 않음. Top-50 생성에 사용한 가중치를 아직 확인할 수 없어 weights.json은 빈 배열입니다.')
 # Preserve the current best as an explicitly interim, non-exported candidate.
 p=RUN/'recbole_ckpt/resumed-best.pth'
 if not p.exists():p=next((RUN/'recbole_ckpt').glob('*.pth'))
 ep=inspection[p.name]['epoch'];saved=snapshot(p,DL/f'SASRec-interim-best-epoch{ep}.pth');download_files.append(saved)
 weight_label=f'중간 최적 epoch {ep}: `{saved}`. Top-50 생성에 아직 사용하지 않음.'
if not completed:missing.append('완료된 최종 테스트 결과 없음: metrics.csv는 헤더만 포함하며 중간 검증 점수를 테스트 지표로 넣지 않았습니다.')
dump(OUT/'weights.json',weights);dump(OUT/'provenance/checkpoint-inventory.json',inspection)
if export_info:dump(OUT/'provenance/topk-export.json',export_info)
# Each binary is also split at 20 MiB for download services with small limits.
parts=[];restore=['#!/usr/bin/env bash','set -eu','cd -- "$(dirname -- "$0")"']
for p in download_files:
 if p.stat().st_size>20*1024*1024:
  names=[]
  with p.open('rb') as f:
   i=1
   while block:=f.read(20*1024*1024):
    part=DL/(p.name+f'.part{i:03d}');part.write_bytes(block);parts.append(part);names.append(part.name);i+=1
  h=hashlib.sha256()
  for part in [DL/n for n in names]:h.update(part.read_bytes())
  assert h.hexdigest()==sha(p)
  restore.append('cat '+' '.join("'"+n+"'" for n in names)+" > '"+p.name+"'")
restore.append('sha256sum -c SHA256SUMS')
(DL/'restore.sh').write_text('\n'.join(restore)+'\n')
(DL/'SHA256SUMS').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in download_files))
index=[{'file':p.name,'bytes':p.stat().st_size,'sha256':sha(p),'local_path':str(p)} for p in download_files+parts]
dump(OUT/'download-files.json',{'files':index,'restore_script':str(DL/'restore.sh'),'checksum_file':str(DL/'SHA256SUMS'),'topk':export_info,'note':'Binary weights and topk are separate from the results folder ZIP. Interim weights are not final exported weights.'})
status_label={'completed':'완료','training':'진행 중','evaluating':'진행 중 (최종 테스트 평가)','interrupted':'중단 (미완료)','failed':'실패','starting_resume':'재개 준비 중'}.get(s['state'],s['state'])
value=lambda k:rows[0][k] if rows else '—'
hours=lambda v:f'{v/3600:.3f}시간 ({v:.2f}초)'
readme=f'''# CDS & Vinyl — session_L

- 담당 조건: **baseline × SASRec 1개**. 상태: **{status_label}** (`{s['state']}`).
- 신규 조건 1건, 기존 완료 결과 재사용 0건. 재개 횟수: {len(s.get('resumptions',[]))}회.
- 마지막 완료 epoch: {last_epoch}. epoch는 RecBole 로그와 같은 **0부터 시작**하는 표기입니다.
- 생성 시각: {datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat()} (Asia/Seoul).

## 최종 테스트 지표 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SASRec | {status_label} | {value('recall@20')} | {value('ndcg@20')} | {value('arp@20')} | {value('aplt@20')} | {value('tail_recall@20')} | {value('gini@20')} | {value('coverage@20')} |

`metrics.csv`에는 완료된 백본의 원본 최종 테스트 CSV를 바이트 그대로 복사합니다. K=10·20·50의 모든 지표와 원래 정밀도를 유지합니다. 완료 전에는 헤더만 있습니다. 검증 성능은 테스트 성능이 아닙니다.

## 모델 선택 및 시간

| 백본 | 최적 epoch | 검증 NDCG@20 | 학습 로그 시간 합계 | 검증 로그 시간 합계 |
|---|---:|---:|---|---|
| SASRec | {best_epoch} | {best_score} | {hours(training_seconds)} | {hours(validation_seconds)} |

시간은 원본 및 재개 로그의 실제 완료 epoch/검증에 기록된 시간을 합산했습니다. 재학습한 epoch는 포함하고, 로그 없이 중단된 epoch·데이터 구성·내보내기·중단 대기 시간은 포함하지 않습니다. 따라서 전체 실행 경과 시간과 다릅니다. 시작·재개·종료 시각은 `training-status.json` 및 `logs/resources.jsonl`에 보관합니다.

## 실험 조건과 데이터

- 데이터: 첨부 CDS & Vinyl 원본 고정 분할, train **1,305,012**, valid/test 각각 **123,876**행, 상품 **89,370**개.
- `train.csv`, `valid.csv`, `test.csv`, `item_stats.csv`, `meta.json` 등 원본 입력의 SHA-256을 최초 기록과 다시 대조했습니다. 평가 분할·원본 인기도 통계를 재계산하거나 변경하지 않았습니다.
- 윤지 고정 `src/intervene.py --method baseline --budget_frac 0.05 --seed 1`: 요청 예산 **65,251건**, 실제 편집 **0건**. 편집 전후 train 모두 1,305,012행이며 바이트 해시가 같습니다.
- 실제 학습 train SHA-256: `{digest}`.
- 공통 학습·평가: 첨부 CoSeRec 고정 소스 `src/run_backbone.py`, `src/evaluate.py`, `config/sasrec.yaml`. CPU, seed=1, 최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 모델 선택, Top-50, test K=10/20/50.
- 배치: train=2048, eval=4096, history length=50. 임의 축소 없음. CPU 4 threads, jemalloc.
- 고정 커밋(프로토콜 명시): yunji `2749d9c41892b3c949f1f69b6b93e79577bf6ec0`, CoSeRec `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`. 코드 전용 ZIP이므로 Git 커밋 이력 자체는 독립 검증 불가. 실제 소스 해시는 `provenance/source_sha256.json`.

## 중단·재개 이력과 재현성

첫 실행은 epoch 25 완료 후 프로세스가 사라졌습니다. epoch 24의 모델·옵티마이저·조기 종료 상태에서 epoch 25를 다시 학습했습니다. 최초 체크포인트에는 난수 상태가 없어 중단 없는 실행과 비트 단위로 같은 결과를 보장할 수 없습니다. seed=1과 학습·평가 설정은 유지했습니다. 첫 재개부터 검증 시점마다 RNG와 dataloader generator를 포함한 `resume-latest.pth`를 저장했으며, 세 번째 재개부터 매 epoch 저장으로 강화했습니다. 검증 epoch는 검증 및 조기 종료 상태 갱신 후 저장합니다. 재개 래퍼는 첨부 고정 학습·평가 소스를 수정하지 않고 실행합니다. 각 재개 근거와 상태는 `provenance/` 및 `training-status.json`에 있습니다.

## 가중치 및 Top-50 보관

- {weight_label}
- `weights.json`은 요청한 배열 형식이며 각 항목은 `backbone`, `checkpoint`, `bytes`, `sha256`, `local_path`만 포함합니다. 실제 Top-50 내보내기에 쓰인 최적 체크포인트를 학습 로그·체크포인트 epoch·최종 manifest로 확인한 경우에만 기입합니다.
- 실제 `.pth`와 `topk.csv.gz`는 결과 폴더 ZIP에 넣지 않고 별도로 보관합니다. 목록·해시는 `download-files.json`. 원본 `.pth` 및 원본 `topk.csv`도 실행 디렉터리에 보존합니다.
- 20 MiB보다 큰 별도 파일은 `.part001` 순서로 분할본도 제공합니다. 같은 파일의 모든 part, `restore.sh`, `SHA256SUMS`를 같은 디렉터리에 받은 후 `bash restore.sh`로 결합·검증합니다. `topk.csv.gz`는 `gzip -dk SASRec-topk.csv.gz`로 원래 CSV를 복원합니다.

## 누락 및 전달 범위

'''
readme+='\n'.join('- '+x for x in missing) if missing else '- 요청한 최종 산출물 누락 없음.'
readme+='\n- 프로토콜 근거는 제공된 `youngmin_protocol_only.zip`의 README.md, run_experiments.py, apply_methods.py, sources.json입니다. 네 파일과 해시는 `provenance/youngmin_protocol/` 및 `provenance/protocol-reference.json`에 포함했습니다. ZIP에는 session_D 실제 폴더가 없으므로 결과 디렉터리와 weights 배열은 사용자가 명시한 구조를 적용했습니다. 이 전달본은 로컬 결과 폴더이며 원격 브랜치 커밋/푸시는 수행하지 않았습니다.\n'
(OUT/'README.md').write_text(readme)
# ZIP names reproduce the requested repository-relative directory tree.
output=DL/'session_L_results.zip';tmp=output.with_suffix('.tmp.zip')
with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in sorted(OUT.rglob('*')):
  if p.is_file():z.write(p,p.relative_to(W))
with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
tmp.replace(output)
print(json.dumps({'state':s['state'],'completed_metrics_rows':len(rows),'weights_entries':len(weights),'results_zip':str(output),'download_files':index,'missing':missing},indent=2,ensure_ascii=False))
