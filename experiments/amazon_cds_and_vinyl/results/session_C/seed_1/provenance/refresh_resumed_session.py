"""Refresh session_C from actual status, including checkpoint continuation provenance."""
import csv
import datetime as dt
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import export_session_C as old

BASE,OUT,DOWNLOAD=old.BASE,old.OUT,old.DOWNLOAD

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

def main():
    state=json.loads((BASE/'training-status.json').read_text())
    for part in ['manifests','logs','provenance','results']:(OUT/part).mkdir(parents=True,exist_ok=True)
    shutil.copy2(BASE/'training-status.json',OUT/'training-status.json')
    for path in (BASE/'logs').glob('*.log'):shutil.copy2(path,OUT/'logs'/path.name)
    for name in ['resume-restoration.json','resume-progress.json','interruption-alert.json','monitor.json',
                 'resume_backbone.py','resume_supervisor.py','refresh_resumed_session.py']:
        if (BASE/name).exists():shutil.copy2(BASE/name,OUT/'provenance'/name)
    groups=json.loads((OUT/'downloads.json').read_text())
    weights=[];rows=[];fields=None;topks=[];model_details=[]
    inspection=json.loads((BASE/'checkpoint-inspection.json').read_text())
    for model,e in state['runs'].items():
        run=Path(e['run_dir']);manifest=json.loads((run/'manifest.json').read_text())
        shutil.copy2(run/'manifest.json',OUT/'manifests'/f'{model}.json')
        if e['state']!='completed':continue
        with Path(e['test_csv']).open(newline='') as f:
            reader=csv.DictReader(f)
            if fields is None:fields=reader.fieldnames
            assert fields==reader.fieldnames
            values=list(reader);assert len(values)==1;rows.extend(values)
        shutil.copy2(e['test_csv'],OUT/'results'/f'{model}_test.csv')
        best=Path(e.get('best_checkpoint_path',inspection[model]['path']))
        # Verify a self-generated checkpoint using the supplied compatibility layer.
        sys.path.insert(0,str(BASE/'code/method_coserec/src'));import _compat
        import torch
        checkpoint=torch.load(best,map_location='cpu',weights_only=False)
        assert checkpoint['epoch']==manifest['best_epoch']
        assert checkpoint['best_valid_score']==manifest['best_valid_score']
        log=Path(e['log']).read_text()
        assert f'restored the best validation epoch ({checkpoint["epoch"]}) from {best.name}' in log
        weights.append({'backbone':model,'checkpoint':best.name,'bytes':best.stat().st_size,'sha256':sha(best),'local_path':str(best)})
        download=DOWNLOAD/(best.name if model=='BPR' else 'LightGCN_best.pth')
        old.link_file(best,download)
        group=f'{model}_best'
        if not any(g['group']==group for g in groups):groups.append(old.bundle_file(group,download,'Top-50 생성에 실제 사용된 최적 체크포인트'))
        topk=run/'topk.csv';assert sha(topk)==e['topk_sha256']
        target=DOWNLOAD/f'{model}_topk.csv';old.link_file(topk,target)
        compressed=DOWNLOAD/f'{model}_topk.csv.gz'
        if not compressed.exists():
            with topk.open('rb') as src,compressed.open('wb') as f:
                with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as dst:shutil.copyfileobj(src,dst)
        group=f'{model}_topk_gzip'
        if not any(g['group']==group for g in groups):groups.append(old.bundle_file(group,compressed,'Top-50 CSV 무손실 gzip 압축본'))
        topks.append({'backbone':model,'sha256':sha(topk),'local_path':str(target),'compressed_local_path':str(compressed),
                      'users':123876,'topk':50,'rows':6193800,'bytes':topk.stat().st_size})
        model_details.append({'backbone':model,'best_epoch_zero_based':manifest['best_epoch'],
                              'best_valid_ndcg20':manifest['best_valid_score'],'checkpoint':str(best)})
    with (OUT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    dump('weights.json',weights);dump('downloads.json',groups);dump('topk-files.json',topks)
    edited=json.loads((OUT/'edited-train-sha256.json').read_text())
    for e in edited:e['state']=state['runs'][e['backbone']]['state']
    dump('edited-train-sha256.json',edited)
    readme=OUT/'README.md'
    previous=OUT/'provenance/README-before-resume.md'
    if not previous.exists():shutil.copy2(readme,previous)
    stamp=dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat()
    lines=['# Amazon CDs & Vinyl — session_C','',f'갱신: {stamp} (Asia/Seoul). 담당 C: random_add × BPR, LightGCN.','',
           '## 현재 상태와 최종 테스트 @20','',
           '| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    by_model={r['backbone']:r for r in rows}
    for model,e in state['runs'].items():
        r=by_model.get(model,{})
        values=[r.get(k,'—') for k in ['recall@20','ndcg@20','arp@20','aplt@20','tail_recall@20','gini@20','coverage@20']]
        lines.append('| '+' | '.join([model,e['state'],*values])+' |')
    lines.extend(['','## 최적 모델과 소요 시간','',
                  '| 백본 | 최적 epoch (0 기준) | valid NDCG@20 | 해당 실행 구간 시간 |','|---|---:|---:|---|'])
    for model,e in state['runs'].items():
        detail=next((d for d in model_details if d['backbone']==model),{})
        start=dt.datetime.fromisoformat(e['started_at_utc'])
        end=dt.datetime.fromisoformat(e.get('completed_at_utc',dt.datetime.now(dt.timezone.utc).isoformat()))
        seconds=(end-start).total_seconds()
        elapsed=old.duration(seconds)+(' (진행 중/관측 시점)' if e['state']!='completed' else '')
        lines.append(f'| {model} | {detail.get("best_epoch_zero_based","미완료")} | {detail.get("best_valid_ndcg20","미완료")} | {elapsed} |')
    lines.extend(['','## 재개 기록','',
        '사용자의 이어서 재개 지시에 따라 LightGCN 시도 2의 epoch 44 체크포인트에서 epoch 45부터 시도 3을 재개했습니다.',
        '모델·옵티마이저·조기 종료 상태를 복원했습니다. 이전 로그에만 있던 epoch 45는 저장본이 없어 다시 계산합니다.',
        '원본 프로토콜 큐는 미완료 작업을 처음부터 시작하지만 이번 명시적 재개 지시를 우선했습니다.',
        '기존 체크포인트에는 난수 진행 상태가 없어 seed 1 초기화로 이어갔으며, 중단 없는 실행과 동일한 샘플링 경로를 보장할 수 없습니다.',
        '이후 복구용 latest.pth는 모델·옵티마이저·조기 종료 상태 및 Python/NumPy/Torch RNG와 train/valid loader generator 상태를 저장합니다.',
        'latest.pth는 복구용이며, Top-50은 검증 최적 best-resumed.pth에서 생성됩니다. 검증 경계는 검증/모델 선택 완료 후에 저장합니다.',
        '원본 공통 run_backbone.py·evaluate.py·YAML은 변경하지 않고 별도 래퍼로 상태 복원/원자적 저장/heartbeat만 추가했습니다.',
        '이전 중단 시도 1/2의 epoch·시간·가중치 위치·실험 조건은 provenance/README-before-resume.md에 보존했습니다.',
        '시도 1/2의 소요 시간은 각각 약 8시간 19분, 9시간 22분(마지막 로그까지)이며 위 표의 재개 구간과 구분합니다.',
        '','## 고정 실험 조건','',
        '원본 train 1,305,012행, valid/test 각 123,876행. random_add 요청/적용 65,251건, 편집 후 1,370,263행.',
        '편집 train SHA-256: baeb6aaeff8e85cc6e3a4258e1bae7746a8dce5330c4185566a2260ee9d52b9c.',
        '윤지 원본 편집 파일을 두 백본이 공유하고 원본 평가 분할·인기도 통계를 그대로 사용합니다.',
        'CPU·seed1·총 최대300epochs·eval_step5·stopping_step4·valid NDCG@20·Top50·최종 K10/20/50 유지.',
        'train/eval/export batch 2048/4096/512. 데이터·배치·검증 설정을 축소하지 않았습니다.',
        '','## 산출물과 누락','',
        'metrics.csv는 완료된 백본만 K10/20/50 전체 지표를 원본 문자열 정밀도로 포함합니다.',
        'weights.json은 backbone/checkpoint/bytes/sha256/local_path의 JSON 배열이며 실제 최적 복원 로그와 manifest를 확인한 가중치만 포함합니다.',
        '실제 .pth와 Top50 CSV/gzip은 /workspace/downloads/session_C/에 별도 보존하고 DOWNLOADS.md에 링크합니다. 25MiB 분할본 복원은 RESTORE.md를 따릅니다.',
        '원본 데이터 메타·입력 및 편집 train 해시·실제 manifests/logs·현재 상태는 이 폴더에 보존됩니다.',
        '이전의 verification.json은 최초 BPR 패키지 검증 시점의 기록이며 최신 수집 검증은 resumed-verification.json입니다.',
        'Git checkout이 없어 youngmin 브랜치 커밋/push는 하지 않았으며 요청한 경로의 로컬 결과 ZIP을 제공합니다.'])
    incomplete=[m for m,e in state['runs'].items() if e['state']!='completed']
    lines.append('미생성 최종 산출물: '+(', '.join(m+' 최종 테스트 CSV/Top50/완료 manifest/최종 Top50용 가중치' for m in incomplete) if incomplete else '없음. 두 백본 모두 완료.'))
    lines.extend(['','체크포인트/최적 epoch 확인:','',json.dumps(model_details,ensure_ascii=False,indent=2)])
    readme.write_text('\n'.join(lines)+'\n')
    index=['# session_C 별도 다운로드','',f'[결과 ZIP]({DOWNLOAD/"session_C_results.zip"})','']
    for item in groups:
        index.extend([f'## {item["group"]}','',item['description'],'',f'[전체 파일]({item["local_path"]})',''])
        index.extend(f'- [{p["file"]}]({p["local_path"]})' for p in item['parts']);index.append('')
    for item in topks:index.extend(['',f'[{item["backbone"]} Top-50 원본 CSV]({item["local_path"]})'])
    (OUT/'DOWNLOADS.md').write_text('\n'.join(index)+'\n');shutil.copy2(OUT/'DOWNLOADS.md',DOWNLOAD/'DOWNLOADS.md')
    # Verify actual source CSV field strings and live data hashes on every refresh.
    for r in rows:
        with Path(state['runs'][r['backbone']]['test_csv']).open(newline='') as f:assert list(csv.DictReader(f))==[r]
    data_hash=json.loads((OUT/'data-sha256.json').read_text())
    assert all(sha(old.DATA/name)==value for name,value in data_hash.items())
    dump('resumed-verification.json',{'completed_backbones':[r['backbone'] for r in rows],
         'metric_strings_match_original':True,'weights_epoch_score_log_verified':True,
         'original_input_hashes_unchanged':True,'status_snapshot_at_utc':state['updated_at_utc']})
    hashes={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='file-sha256.json'}
    dump('file-sha256.json',hashes)
    target=DOWNLOAD/'session_C_results.zip';temp=target.with_name(target.name+'.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():z.write(p,str(Path('experiments/amazon_cds_and_vinyl/results/session_C')/p.relative_to(OUT)))
    with zipfile.ZipFile(temp) as z:assert z.testzip() is None
    temp.replace(target)
    (DOWNLOAD/'session_C_results.zip.sha256').write_text(sha(target)+'  session_C_results.zip\n')
    print('Refreshed session_C:',state['queue_state'],'metrics rows:',len(rows),flush=True)

if __name__=='__main__':main()
