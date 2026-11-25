"""Package existing completed results; never train or evaluate a model."""
import csv
import datetime as dt
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import os
import zipfile

BASE = Path('/workspace/cds_random_add_C')
DATA = Path('/workspace/inputs/CDs_and_Vinyl_benchmark_data/amazon_cds_and_vinyl')
OUT = Path('/workspace/experiments/amazon_cds_and_vinyl/results/session_C')
DOWNLOAD = Path('/workspace/downloads/session_C')

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write_json(name, obj):
    (OUT/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')

def link_file(src, dst):
    if dst.exists():
        assert digest(src) == digest(dst), dst
    else:
        os.link(src, dst)

def bundle_file(group, src, description):
    """Raw files remain downloadable; 25 MiB parts support smaller limits."""
    parts = []
    with src.open('rb') as f:
        i = 1
        while block := f.read(25*1024*1024):
            part = DOWNLOAD/f'{src.name}.part{i:03d}'
            part.write_bytes(block)
            parts.append({'file':part.name,'bytes':len(block),'sha256':hashlib.sha256(block).hexdigest(),'local_path':str(part)})
            i += 1
    return {'group':group,'file':src.name,'description':description,'bytes':src.stat().st_size,
            'sha256':digest(src),'local_path':str(src),'parts':parts}

def last_log_event(log):
    lines=log.read_text().splitlines()
    pattern=r'^(\d{2} \w{3} \d{2}:\d{2})\s+INFO\s+epoch (\d+) training'
    events=[re.match(pattern,line) for line in lines]
    events=[m for m in events if m]
    if not events:
        return None,None
    # Original RecBole log timestamps use the host's UTC+08 timezone, minute precision.
    m=events[-1]
    stamp=dt.datetime.strptime('2026 '+m[1],'%Y %d %b %H:%M').replace(tzinfo=dt.timezone(dt.timedelta(hours=8)))
    return int(m[2]),stamp

def duration(seconds):
    h, r=divmod(int(seconds),3600); m,s=divmod(r,60)
    return f'{h}시간 {m}분 {s}초'

def main():
    OUT.mkdir(parents=True,exist_ok=True); DOWNLOAD.mkdir(parents=True,exist_ok=True)
    for name in ['manifests','logs','provenance','results']:
        (OUT/name).mkdir(exist_ok=True)
    status=json.loads((BASE/'training-status.json').read_text())
    inspection=json.loads((BASE/'checkpoint-inspection.json').read_text())
    inputs=json.loads((BASE/'input_inventory.json').read_text())
    for name,info in inputs.items():
        assert digest(DATA/name)==info['sha256'],name
    shutil.copy2(DATA/'meta.json',OUT/'data-meta.json')
    write_json('data-sha256.json',{name:digest(DATA/name) for name in inputs})
    shutil.copy2(BASE/'training-status.json',OUT/'training-status.json')
    for name in ['provenance.json','input_inventory.json','edit_validation.json','resolved_configs.json',
                 'split_validation.json','checkpoint-inspection.json','training-status.before-session-export.json','environment.txt']:
        if (BASE/name).exists():shutil.copy2(BASE/name,OUT/'provenance'/name)
    for name in ['queue.log','intervention.log','install-torch.log','install-recbole.log','install-runtime.log']:
        if (BASE/name).exists():shutil.copy2(BASE/name,OUT/'logs'/name)
    for p in (BASE/'interrupted_attempts').glob('*/LightGCN.log'):
        shutil.copy2(p,OUT/'logs'/f'{p.parent.name}.log')
    for p in (BASE/'interrupted_attempts').glob('*/interruption.json'):
        shutil.copy2(p,OUT/'provenance'/f'{p.parent.name}-interruption.json')

    rows=[];fieldnames=None;weights=[];edited=[];downloads=[];topk_info=[]
    shared=digest(BASE/'interventions/random_add-s1/train_edited.csv')
    for model,e in status['runs'].items():
        run=Path(e['run_dir']); log=BASE/'logs'/f'{model}.log'
        shutil.copy2(run/'manifest.json',OUT/'manifests'/f'{model}.json')
        shutil.copy2(log,OUT/'logs'/f'{model}.log')
        actual=digest(run/'train_edited.csv');assert actual==shared
        edited.append({'backbone':model,'method':'random_add','seed':1,'budget_frac':0.05,
                       'budget_requested':65251,'n_edits_actual':65251,'n_train_before':1305012,
                       'n_train_after':1370263,'sha256':actual,'bytes':(run/'train_edited.csv').stat().st_size,
                       'local_path':str(run/'train_edited.csv'),'state':e['state']})
        if e['state']!='completed':
            continue
        result=Path(e['test_csv'])
        # Use csv strings: no float parse/reserialize, so every metric retains its exact source precision.
        with result.open(newline='') as f:
            reader=csv.DictReader(f)
            if fieldnames is None:fieldnames=reader.fieldnames
            assert fieldnames==reader.fieldnames
            model_rows=list(reader);assert len(model_rows)==1
            rows.extend(model_rows)
        shutil.copy2(result,OUT/'results'/f'{model}_test.csv')
        manifest=json.loads((run/'manifest.json').read_text())
        info=inspection[model];checkpoint=Path(info['path'])
        assert info['epoch']==manifest['best_epoch']
        assert info['best_valid_score']==manifest['best_valid_score']
        assert f'restored the best validation epoch ({info["epoch"]}) from {checkpoint.name}' in log.read_text()
        full=DOWNLOAD/checkpoint.name;link_file(checkpoint,full)
        weights.append({'backbone':model,'checkpoint':checkpoint.name,'bytes':checkpoint.stat().st_size,
                        'sha256':digest(checkpoint),'local_path':str(checkpoint)})
        downloads.append(bundle_file(f'{model}_best',full,'Top-50 생성에 실제 사용된 최적 체크포인트'))
        topk=run/'topk.csv';assert digest(topk)==e['topk_sha256']
        full_topk=DOWNLOAD/f'{model}_topk.csv';link_file(topk,full_topk)
        compressed=DOWNLOAD/f'{model}_topk.csv.gz'
        with topk.open('rb') as src, compressed.open('wb') as dst:
            with gzip.GzipFile(filename='',fileobj=dst,mode='wb',mtime=0) as gz:
                shutil.copyfileobj(src,gz)
        with topk.open('rb') as f:
            n=sum(1 for _ in f)-1
        assert n==123876*50
        topk_info.append({'backbone':model,'rows':n,'users':123876,'topk':50,
                          'sha256':digest(topk),'bytes':topk.stat().st_size,'local_path':str(full_topk),
                          'compressed_local_path':str(compressed)})
        downloads.append(bundle_file(f'{model}_topk_gzip',compressed,'Top-50 CSV의 무손실 gzip 압축본; 해제 후 원본 CSV 해시 확인'))

    # Preserve incomplete LightGCN checkpoints separately; none qualify for weights.json.
    for attempt,checkpoint in [('attempt1', next((BASE/'interrupted_attempts/LightGCN-attempt-1/run/recbole_ckpt').glob('*.pth'))),
                               ('attempt2',Path(inspection['LightGCN']['path']))]:
        full=DOWNLOAD/f'INCOMPLETE_LightGCN_{attempt}_{checkpoint.name}'
        link_file(checkpoint,full)
        downloads.append(bundle_file(f'LightGCN_incomplete_{attempt}',full,
                         '중단된 학습의 중간 체크포인트. 최종 결과가 아니며 Top-50 생성에 사용되지 않음.'))

    with (OUT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader();writer.writerows(rows)
    write_json('weights.json',weights)
    write_json('edited-train-sha256.json',edited)
    write_json('topk-files.json',topk_info)
    write_json('downloads.json',downloads)
    index=['# session_C 별도 다운로드', '',
           f'[결과 ZIP]({DOWNLOAD/"session_C_results.zip"})', '',
           f'[BPR Top-50 원본 CSV]({DOWNLOAD/"BPR_topk.csv"})', '',
           '전체 파일 다운로드가 제한되면 같은 그룹의 조각을 모두 받고 RESTORE.md를 따라 복원하세요.', '']
    for item in downloads:
        index.extend([f'## {item["group"]}', '', item['description'], '',
                      f'[전체 파일]({item["local_path"]}) — {item["bytes"]:,} bytes', '',
                      f'SHA-256: `{item["sha256"]}`', '', '분할 파일:', ''])
        index.extend(f'- [{part["file"]}]({part["local_path"]})' for part in item['parts'])
        index.append('')
    (OUT/'DOWNLOADS.md').write_text('\n'.join(index)+'\n')
    shutil.copy2(OUT/'DOWNLOADS.md',DOWNLOAD/'DOWNLOADS.md')
    bpr=next(r for r in rows if r['backbone']=='BPR')
    bpr_e=status['runs']['BPR'];bpr_m=json.loads((OUT/'manifests/BPR.json').read_text())
    bpr_elapsed=(dt.datetime.fromisoformat(bpr_e['completed_at_utc'])-dt.datetime.fromisoformat(bpr_e['started_at_utc'])).total_seconds()
    light_e=status['runs']['LightGCN'];last_epoch,last_stamp=last_log_event(BASE/'logs/LightGCN.log')
    light_elapsed=(last_stamp-dt.datetime.fromisoformat(light_e['started_at_utc'])).total_seconds()
    prior=status['interrupted_attempts'][0]
    p_epoch,p_stamp=last_log_event(BASE/'interrupted_attempts/LightGCN-attempt-1/LightGCN.log')
    prior_elapsed=(p_stamp-dt.datetime.fromisoformat(prior['started_at_utc'])).total_seconds()
    generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat()
    readme=f'''# Amazon CDs & Vinyl — session_C

정리 시각: {generated} (Asia/Seoul). 담당 C: `random_add × BPR, LightGCN`.
고유 실험 조건은 신규 2건·기존 결과 재사용 0건입니다. BPR 완료 1건, 진행 중 0건,
LightGCN 중단 1건이며, LightGCN은 두 차례 시도 모두 중단되었습니다. 이 폴더 정리는 기존 파일만 사용하며 학습을 재시작하지 않았습니다.

## 상태와 테스트 지표 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 완료 | {bpr['recall@20']} | {bpr['ndcg@20']} | {bpr['arp@20']} | {bpr['aplt@20']} | {bpr['tail_recall@20']} | {bpr['gini@20']} | {bpr['coverage@20']} |
| LightGCN | 중단 | — | — | — | — | — | — | — |

`metrics.csv`에는 완료된 BPR의 K=10·20·50 전체 지표 1행만 넣었습니다.
CSV의 모든 필드는 원본 테스트 CSV 문자열을 그대로 보존하며, 부동소수점 재변환이나 반올림을 하지 않았습니다.
평가 사용자는 123,876명, tail 테스트 지원 수는 55,392명입니다.

## 모델 선택과 시간

| 백본/시도 | 최적 checkpoint epoch (0 기준) | valid NDCG@20 | 마지막 학습 epoch (0 기준) | 소요 시간 |
|---|---:|---:|---:|---|
| BPR | {bpr_m['best_epoch']} | {bpr_m['best_valid_score']} | 189 | {duration(bpr_elapsed)} (학습 시작~최종 테스트 평가 완료) |
| LightGCN 시도 1 | 39 (중간) | 0.0271 (중간) | {p_epoch} | 약 {duration(prior_elapsed)} (마지막 학습 로그까지) |
| LightGCN 시도 2 | 44 (중간) | 0.0286 (중간) | {last_epoch} | 약 {duration(light_elapsed)} (마지막 학습 로그까지) |

epoch 164는 165번째 epoch입니다. BPR은 epoch 189 이후 조기 종료하고 epoch 164의 최적 가중치를 복원해 Top-50을 생성했습니다.
최적 체크포인트의 epoch·검증 점수, manifest, 실제 복원 로그가 일치하는지 확인했습니다.
LightGCN 중간 점수는 최종 테스트 결과가 아닙니다. 두 번째 시도는 epoch 45 학습/44 검증까지 기록한 뒤 프로세스가 사라졌습니다.
정확한 중단 시각·원인은 알 수 없고 종료 코드와 traceback도 없습니다.
기존 상태 파일에 남은 `training`은 실제 프로세스 부재를 확인해 `interrupted`로 정정했습니다.
시간은 원본 상태의 UTC 시각을 사용했고, 중단 시도는 UTC+08 호스트 로그(분 단위)를 기준으로 산정한 대략적인 하한입니다.

## 실험 조건

- 데이터: 제공된 CDS & Vinyl ZIP 그대로. train 1,305,012행, valid/test 각 123,876행, 상품 89,370개.
- 편집: 윤지 원본 `src/intervene.py --method random_add --budget_frac 0.05 --seed 1`.
- 요청 65,251건, 실제 추가 65,251건, 제거 0건, 편집 후 train 1,370,263행.
- 편집 파일은 한 번 생성해 BPR/LightGCN이 공유. 추가된 쌍의 중복/held-out 중첩 0건.
- 편집 train SHA-256: `{shared}`.
- 원본 valid/test/item_stats/meta와 train 해시가 최초 입력 기록과 일치함을 다시 확인했습니다.
- 공통 코드: 첨부 CoSeRec `src/run_backbone.py`, `src/evaluate.py`, 백본 YAML 원본 유지.
- CPU, seed 1, 최대 300 epochs, eval_step 5, stopping_step 4, valid NDCG@20 선택.
- train/eval/export batch 2048/4096/512, embedding 64, learning_rate 0.001; LightGCN n_layers 2.
- 전체 상품 검증, Top-50 생성, 최종 테스트 K=10·20·50. 배치·데이터·검증 설정을 줄이지 않았습니다.
- 출처 파일에 명시된 커밋: 윤지 `2749d9c41892b3c949f1f69b6b93e79577bf6ec0`, CoSeRec `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`.
  첨부 ZIP에는 Git 이력이 없어 커밋 정체성은 독립 검증할 수 없으며, 실제 소스 파일 해시를 provenance에 보관합니다.

## 가중치와 Top-50 보관

`weights.json`은 영민 형식에 맞춘 JSON 배열이며 각 항목은 정확히 `backbone`, `checkpoint`, `bytes`, `sha256`, `local_path` 키를 가집니다.
완료된 BPR 최적 `.pth`만 들어 있습니다. checkpoint 내부 epoch 164, valid NDCG@20 0.0303과 실제 복원 로그가 일치합니다.
원본 가중치 위치: `{weights[0]['local_path']}`.
별도 다운로드 원본 `.pth`: `{DOWNLOAD/weights[0]['checkpoint']}`.
BPR Top-50 원본: `{DOWNLOAD/'BPR_topk.csv'}` (6,193,800행), gzip: `{DOWNLOAD/'BPR_topk.csv.gz'}`.
LightGCN 시도 1/2의 중간 `.pth`도 `INCOMPLETE_` 접두사로 별도 다운로드 보존합니다.
이들은 Top-50 생성에 사용되지 않았으므로 `weights.json`에 넣지 않았습니다.
전체 파일/분할 파일의 경로·bytes·SHA-256은 `downloads.json`, Top-50 정보는 `topk-files.json`에 있습니다.

결과 ZIP은 작은 보고서·manifest·로그·메타데이터만 포함합니다. 실제 `.pth`와 `topk.csv`는 ZIP 밖에 별도 보존됩니다.
큰 파일 다운로드 제한에 대비해 가중치와 gzip을 25 MiB 조각으로도 제공하며 `RESTORE.md`와 `restore.py`로 복원·검증할 수 있습니다.

## 파일 구조와 누락

- `metrics.csv`: 완료된 최종 테스트만, 원래 정밀도 그대로.
- `manifests/BPR.json`, `manifests/LightGCN.json`: 실제 원본 manifest. LightGCN은 학습 미완료로 편집 정보만 있습니다.
- `logs/`: BPR/LightGCN 실제 학습·평가 로그, 시도 1 중단 로그, 큐·편집·설치 로그.
- `training-status.json`: 완료/중단을 구분한 현재 상태와 원래 실행 명령.
- `data-meta.json`, `data-sha256.json`, `edited-train-sha256.json`: 원본 메타와 실제 입력/학습 train 해시.
- `provenance/`: 설정·입력·편집 검증, 체크포인트 확인, 최초 상태 사본, 코드 해시·환경 기록.
- 누락: LightGCN 최종 테스트 CSV, Top-50, 최종 학습 manifest, 최종 Top-50용 최적 가중치. 중단으로 아직 생성되지 않았습니다.
- 현재 작업공간에는 `youngmin` Git checkout과 원본 `experiments/baby_products/results/session_D/`가 없습니다.
  요청된 경로와 필드 구조로 로컬 폴더를 작성했으며 Git 브랜치 반영·커밋·push는 수행하지 않았습니다.
- 현재 진행 중인 학습이 없어 자동으로 끝날 작업은 없습니다. 후속 학습이 완료되면 새 manifest·실제 Top-50 체크포인트·최종 테스트를 확인해 추가 정리해야 합니다.
'''
    (OUT/'README.md').write_text(readme)
    # Keep all per-file checksums external to their own checksum map.
    hashes={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file() and p.name!='file-sha256.json'}
    write_json('file-sha256.json',hashes)
    zip_path=DOWNLOAD/'session_C_results.zip'
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():z.write(p,str(Path('experiments/amazon_cds_and_vinyl/results/session_C')/p.relative_to(OUT)))
    print(json.dumps({'folder':str(OUT),'zip':str(zip_path),'zip_bytes':zip_path.stat().st_size,
                      'completed_metrics_rows':len(rows),'weights_entries':len(weights),'download_groups':len(downloads)},indent=2))

if __name__=='__main__':main()
