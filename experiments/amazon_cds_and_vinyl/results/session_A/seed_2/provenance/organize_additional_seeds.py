"""Package additional seeds using the existing session_A artifact helpers."""
from pathlib import Path
import argparse
import csv
import datetime as dt
import fcntl
import importlib.util
import json
import re
import shutil
import subprocess
import time
import zipfile
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'additional_seeds'
SESSION=Path('/workspace/experiments/amazon_cds_and_vinyl/results/session_A')
DOWNLOADS=SESSION.parent/'session_A_downloads'
spec=importlib.util.spec_from_file_location('session_artifact_helpers',ROOT/'organize_session_A.py')
H=importlib.util.module_from_spec(spec);spec.loader.exec_module(H)
H.CACHE=ROOT/'additional_seeds_export_cache.json'
H.cache=json.loads(H.CACHE.read_text()) if H.CACHE.exists() else {}

def live():
    p=subprocess.run(['ps','-C','python','-o','args='],capture_output=True,text=True)
    return any('run_additional_seeds.py' in line for line in p.stdout.splitlines())

def write_csv(p,headers,rows):
    with p.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=headers);writer.writeheader();writer.writerows(rows)
    with p.open(newline='') as f:assert list(csv.DictReader(f))==rows

def build():
    with (BASE/'organizer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return build_locked()

def build_locked():
    source=json.loads((BASE/'training-status.json').read_text())
    now=dt.datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
    notification_path=BASE/'notification-state.json'
    notification=json.loads(notification_path.read_text()) if notification_path.exists() else {}
    for name,v in source['data_files'].items():assert H.file_record(H.DATA/name)['sha256']==v['sha256']
    with (SESSION/'metrics.csv').open(newline='') as f:
        reader=csv.DictReader(f);headers=reader.fieldnames;combined=list(reader)
    summaries=[]
    for seed in [2,3]:
        dest=SESSION/f'seed_{seed}';media=DOWNLOADS/f'seed_{seed}'
        for folder in ['manifests','logs','provenance']:(dest/folder).mkdir(parents=True,exist_ok=True)
        media.mkdir(parents=True,exist_ok=True)
        H.MEDIA=media
        entries={name:dict(e) for name,e in source['runs'].items() if e['seed']==seed}
        metrics=[];weights=[];downloads=[];edited=[];verification={};details=[];missing=[]
        for name,e in entries.items():
            model=e['backbone'];run=BASE/'runs'/name
            mfpath=run/'manifest.json'
            if mfpath.exists():shutil.copyfile(mfpath,dest/'manifests'/f'{name}.json')
            texts=[]
            for log in sorted((BASE/'logs').glob(f'{name}*.log')):
                shutil.copyfile(log,dest/'logs'/log.name);texts.append(log.read_text())
            intervention_log=BASE/'logs'/f'intervene-baseline-s{seed}.log'
            if intervention_log.exists():shutil.copyfile(intervention_log,dest/'logs'/intervention_log.name)
            text='\n'.join(texts)
            epochs=re.findall(r'epoch (\d+) training \[time: ([0-9.]+)s',text)
            val=re.findall(r'epoch (\d+) evaluating \[time: ([0-9.]+)s, valid_score: ([0-9.]+)',text)
            best=max(val,key=lambda x:float(x[2])) if val else None
            e.update(last_logged_epoch_zero_based=int(epochs[-1][0]) if epochs else None,
                     best_observed_valid_epoch_zero_based=int(best[0]) if best else None,
                     best_observed_valid_ndcg_at_20=float(best[2]) if best else None,
                     logged_training_validation_seconds=sum(float(x[1]) for x in epochs)+sum(float(x[1]) for x in val))
            train=run/'train_edited.csv'
            if train.exists():
                r=H.file_record(train);assert r['sha256']==source['data_files']['train.csv']['sha256']
                edited.append({'backbone':model,'seed':seed,'rows':1305012,'requested_edits':0,'actual_edits':0,'bytes':r['bytes'],'sha256':r['sha256'],'local_path':str(train)})
            if e['state']=='completed':
                with Path(e['final_test_csv']).open(newline='') as f:
                    reader=csv.DictReader(f);rows=list(reader);assert reader.fieldnames==headers and len(rows)==1
                row=rows[0];assert row['seed']==str(seed) and row['backbone']==model
                metrics.extend(rows);combined.extend(rows)
                mf=json.loads(mfpath.read_text())
                restored=re.findall(r'restored the best validation epoch \((\d+)\) from ([^\r\n]+)',text)
                assert restored
                epoch,filename=restored[-1];checkpoint=run/'recbole_ckpt'/filename.strip()
                info=H.inspect_checkpoint(checkpoint)
                assert info['epoch']==int(epoch)==mf['best_epoch'] and info['backbone']==model
                assert info['best_valid_score']==mf['best_valid_score'] and mf['backbone_seed']==seed
                cp=H.file_record(checkpoint)
                weights.append({'backbone':model,'checkpoint':checkpoint.name,'bytes':cp['bytes'],'sha256':cp['sha256'],'local_path':str(checkpoint)})
                topk=Path(e['topk_csv'])
                verification[model]={'checkpoint':info,'checkpoint_sha256':cp['sha256'],'restoration_log_filename':filename,'topk':H.validate_topk(topk)}
                downloads.extend(H.export_media(model,checkpoint,topk))
                elapsed=e['finished_at_unix']-e['started_at_unix']
                details.append(f'- **{model}: 완료.** 최적 epoch {mf["best_epoch"]}, 검증 NDCG@20 {mf["best_valid_score"]}; 제어기 경과 시간 {H.clock(elapsed)} (중단 대기 포함 가능).')
            else:
                details.append(f'- **{model}: {e["state"]}.** 마지막 완료 epoch {e["last_logged_epoch_zero_based"]}, 관측 최고 검증 NDCG@20 {e["best_observed_valid_ndcg_at_20"]}.')
                missing.append(f'- {model}: 최종 테스트 CSV·Top-50·최종 가중치 미생성 ({e["state"]}).')
        write_csv(dest/'metrics.csv',headers,metrics)
        H.dump(dest/'weights.json',weights)
        H.dump(dest/'edited-train-sha256.json',edited)
        shutil.copyfile(H.DATA/'meta.json',dest/'data-meta.json')
        H.dump(dest/'data-sha256.json',source['data_files'])
        counts={s:sum(e['state']==s for e in entries.values()) for s in sorted({e['state'] for e in entries.values()})}
        H.dump(dest/'training-status.json',{'assignment':'A','seed':seed,'updated_at':now,'counts':counts,'queue_process_present':live(),'runs':entries,'settings':source['settings']})
        H.dump(dest/'provenance/verification.json',verification)
        H.dump(dest/'provenance/source-state.json',source)
        H.dump(dest/'provenance/notification-state.json',notification)
        for p in (BASE/'provenance').glob('*'):
            if p.is_file():shutil.copyfile(p,dest/'provenance'/p.name)
        shutil.copyfile(ROOT/'organize_additional_seeds.py',dest/'provenance/organize_additional_seeds.py')
        H.dump(media/'downloads.json',downloads)
        H.dump(dest/'download-files.json',downloads)
        shutil.copyfile(DOWNLOADS/'restore.py',media/'restore.py')
        shutil.copyfile(DOWNLOADS/'restore.py',dest/'restore-downloads.py')
        links=[f'# 담당 A · seed {seed} 별도 다운로드','',f'갱신 {now}',
               '',f'- [복원 스크립트]({media}/restore.py)',f'- [파일 및 분할본 해시 목록]({media}/downloads.json)','',
               '모든 분할본을 JSON에 기록된 상대 경로로 모으고 `python restore.py`를 실행한다. 원본 파일을 직접 받았다면 분할본은 필요 없다. 조각은 최대 24 MiB이며, 복원 스크립트가 SHA-256을 검증하고 topk.csv.gz를 해제한다.','']
        for artifact in downloads:
            links.extend([f'## {artifact["backbone"]} · {Path(artifact["path"]).name}','',f'- [전체 파일]({artifact["local_path"]})'])
            links.extend(f'- [{Path(p["path"]).name}]({media/p["path"]})' for p in artifact['parts'])
            links.append('')
        (dest/'DOWNLOADS.md').write_text('\n'.join(links)+'\n')
        table=['| 백본 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Gini@20 | Coverage@20 | Tail Recall@20 |','|---|---:|---:|---:|---:|---:|---:|---:|']
        for row in metrics:
            table.append('| '+row['backbone']+' | '+' | '.join(f'{float(row[k]):.8f}' for k in ['recall@20','ndcg@20','arp@20','aplt@20','gini@20','coverage@20','tail_recall@20'])+' |')
        readme=f'''# CDS & Vinyl · 담당 A · baseline · seed {seed}

갱신 {now}. 상태: {json.dumps(counts,ensure_ascii=False)}. 최종 테스트가 끝난 조건만 metrics.csv와 weights.json에 포함한다.

{chr(10).join(details)}

## 최종 테스트 @20

{chr(10).join(table)}

표만 소수점 8자리로 표시한다. metrics.csv에는 완료된 백본의 K=10·20·50 전체 열과 원래 숫자 문자열을 보존한다. epoch는 RecBole과 같은 0부터 시작하는 번호다. 마지막 학습 시간이 아니라 검증 NDCG@20 최고 모델로 Top-50을 생성한다.

## 조건과 출처

- 원본 CDS & Vinyl train 1,305,012행; valid/test 각각 123,876행. 원본 분할·인기도 통계를 유지한다.
- baseline 요청/실제 편집 0/0건. 5% 비교 기준은 65,251건이다. 윤지 baseline 명령을 seed {seed}로 한 번 실행하고 두 백본이 같은 train을 공유한다.
- CPU, seed {seed}, 최대 300 epochs, eval_step 5, stopping_step 4, 검증 NDCG@20 선택, topk 50, 최종 ks 10 20 50.
- 학습 배치 2,048 / 평가 배치 4,096 / export_batch 512, CPU 스레드 4. 원본 config/bpr.yaml 및 config/lightgcn.yaml을 사용한다.
- CoSeRec 소스 커밋 주장: {source['source_commit_claims']['method/coserec']}. 소스 ZIP에는 Git 이력이 없어 커밋의 독립 검증은 불가능하다. 실행 파일 해시를 provenance/source_sha256.json에 보존한다.
- seed 1을 재사용하거나 재학습하지 않는다. seed 2·3은 새 초기화로 학습하며, 공통 run_backbone.py/evaluate.py 파일은 변경하지 않았다.
- 별도 래퍼는 원래 Trainer.fit을 실행하며 검증 직후 모델·옵티마이저·조기 종료·난수·샘플러 상태를 복구용 파일에 추가 저장한다. 재개 시 저장된 상태를 복원하며, 시도별 로그와 이력을 남긴다.

## 가중치·추천·해시와 다운로드

weights.json은 backbone/checkpoint/bytes/sha256/local_path 다섯 키를 가진 JSON 배열이다. 최종 추천 생성에 실제 복원한 최적 .pth만 등록한다. 복원 로그와 체크포인트 내부 epoch·점수 및 최종 manifest를 대조한다.

원본 .pth·topk.csv는 `{BASE}/runs/` 아래에 보존한다. 별도 다운로드 .pth·topk.csv.gz·24 MiB 분할본은 `{media}`에 보존한다. [DOWNLOADS.md](DOWNLOADS.md)의 링크와 restore.py/downloads.json을 사용한다. 작은 결과 ZIP에는 실제 .pth·topk를 포함하지 않는다.

data-meta.json은 원본 meta.json을 바이트 그대로 복사한다. data-sha256.json은 원본 입력 해시, edited-train-sha256.json은 백본별 실제 학습 train의 해시다. 입력 파일 해시를 seed 1 사전 검사와 대조한다.

## 미완료·누락

{chr(10).join(missing) if missing else '- 요청 산출물 누락 없음. 두 백본 최종 테스트 완료.'}

학습·평가 로그는 logs/, 백본별 manifest는 manifests/, 실행 상태와 시도 이력은 training-status.json에 있다. 단순 PID나 체크포인트만으로 완료를 표시하지 않는다. 진행 상황과 완료 시 결과 ZIP은 실행 환경이 유지되는 동안 자동 갱신한다.

중단 알림 자동화 상태: {json.dumps(notification,ensure_ascii=False)}. 계정의 활성 자동화 10개 한도로 알림 재활성화에 실패한 상태라면, 학습과 파일 자동 저장은 계속되지만 사용자 알림은 활성화되지 않은 것이다.
'''
        (dest/'README.md').write_text(readme)
        summaries.append({'seed':seed,'counts':counts,'folder':str(dest)})
    H.dump(H.CACHE,H.cache)
    write_csv(SESSION/'metrics-all-seeds.csv',headers,combined)
    H.dump(SESSION/'additional-training-status.json',{'updated_at':now,'source':source,'seeds':summaries})
    backup=ROOT/'seed1_README_preserved.md'
    if not backup.exists():shutil.copyfile(SESSION/'README.md',backup)
    index=f'''# 담당 A · seed 1 / 2 / 3 결과

추가 실행 갱신: {now}. seed 2·3만 신규 실행하며 seed 1 결과·가중치는 보존한다.

- [seed 2 결과](seed_2/README.md) · [다운로드](seed_2/DOWNLOADS.md)
- [seed 3 결과](seed_3/README.md) · [다운로드](seed_3/DOWNLOADS.md)
- `metrics-all-seeds.csv`: seed 1 및 추가 seed에서 최종 테스트가 완료된 모든 백본의 전체 지표.
- `additional-training-status.json`: 추가 4개 실행의 상태·시도 이력.
- 루트 metrics.csv, weights.json, manifests/, logs/, training-status.json은 기존 **seed 1** 결과다. seed 2·3은 각각 seed_2/, seed_3/에 같은 형식으로 저장한다.

현재 추가 실행 상태: {json.dumps([{'seed':x['seed'],'counts':x['counts']} for x in summaries],ensure_ascii=False)}

---

'''
    (SESSION/'README.md').write_text(index+backup.read_text())
    for seed in [2,3]:
        target=Path(f'/workspace/session_A_seed{seed}_results.zip')
        with zipfile.ZipFile(target.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted((SESSION/f'seed_{seed}').rglob('*')):
                if p.is_file():z.write(p,str(p.relative_to('/workspace')))
        target.with_suffix('.tmp').replace(target)
    target=Path('/workspace/session_A_results.zip')
    with zipfile.ZipFile(target.with_suffix('.additional.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(SESSION.rglob('*')):
            if p.is_file():z.write(p,str(p.relative_to('/workspace')))
    with zipfile.ZipFile(target.with_suffix('.additional.tmp')) as z:assert z.testzip() is None
    target.with_suffix('.additional.tmp').replace(target)
    print(json.dumps({'updated_at':now,'seeds':summaries,'completed_metric_rows':len(combined)}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');args=p.parse_args()
    previous=None
    while True:
        files=[BASE/'training-status.json',*(BASE/'logs').glob('*.log')]
        current=[(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in files if p.name!='organizer.log']
        if current!=previous:build();previous=current
        s=json.loads((BASE/'training-status.json').read_text())
        if not args.watch or s['state'] in ['completed','finished_with_failures','failed']:return
        if not live():build();return
        time.sleep(60)

if __name__=='__main__':main()
