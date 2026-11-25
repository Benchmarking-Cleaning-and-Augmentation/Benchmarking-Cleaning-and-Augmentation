"""Package the assigned J result without treating validation as a test result."""
import argparse
import ast
import csv
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'deliverables'
RUN = ROOT / 'runs/coserec-5pct-SASRec-s1'
DATA = ROOT / 'inputs/CDs_and_Vinyl_benchmark_data/amazon_cds_and_vinyl'
CODE = ROOT / 'inputs/method-coserec_code_only/method_coserec'
DEST = ROOT.parent / 'experiments/amazon_cds_and_vinyl/results/session_J'
DOWNLOAD = ROOT.parent / 'downloads/session_J'
PART_SIZE = 20 * 1024 * 1024
METRICS = ['recall','ndcg','arp','aplt','tail_recall','tail_recall_support','gini','coverage']


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def alive(pid, marker):
    if not pid:
        return False
    try:
        return marker.encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return False


def status():
    raw = read_json(SOURCE/'status.json', {})
    progress = read_json(SOURCE/'resume_progress.json', {})
    state = raw.get('state', 'unknown')
    if state == 'running':
        child = alive(raw.get('child_pid'), 'resume_backbone.py') or alive(raw.get('child_pid'), 'run_backbone.py')
        supervisor = alive(raw.get('supervisor_pid'), 'continue_j.py')
        if not child and not supervisor:
            state = 'interrupted'
    final = SOURCE/'coserec-5pct-SASRec-s1-test.csv'
    if state == 'completed' and not (final.exists() and (RUN/'topk.csv').exists()):
        state = 'incomplete'
    return raw, progress, state


def stable_copy(source, target):
    for _ in range(5):
        before = source.stat()
        temp = target.with_suffix(target.suffix+'.tmp')
        shutil.copyfile(source, temp)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns) and sha(temp) == sha(source):
            temp.replace(target)
            return sha(target)
        temp.unlink(missing_ok=True)
        time.sleep(2)
    raise RuntimeError(f'File did not stabilize: {source}')


def checkpoint_info(path):
    # Only locally generated trusted checkpoints are deserialized.
    sys.path.insert(0, str(CODE/'src'))
    import _compat
    import torch
    cp = torch.load(path, map_location='cpu', weights_only=False)
    return {'epoch': int(cp['epoch']), 'best_valid_score': float(cp['best_valid_score']),
            'seed': int(cp['config']['seed']), 'backbone': str(cp['config']['model'])}


def split_if_large(path):
    pieces = []
    if path.stat().st_size > 32*1024*1024:
        with path.open('rb') as source:
            index = 1
            while data := source.read(PART_SIZE):
                part = path.with_name(path.name+f'.part-{index:03d}')
                part.write_bytes(data)
                pieces.append({'file': str(part), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
                index += 1
        reconstructed = hashlib.sha256()
        for piece in pieces:
            with Path(piece['file']).open('rb') as f:
                for chunk in iter(lambda:f.read(1024*1024),b''):
                    reconstructed.update(chunk)
        assert reconstructed.hexdigest() == sha(path)
    return pieces


def metric_header():
    module = ast.parse((CODE/'src/evaluate.py').read_text())
    columns = next(ast.literal_eval(n.value) for n in module.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'MANIFEST_COLUMNS' for t in n.targets))
    return list(columns)+['n_users_ranked','n_users_with_truth']+[f'{m}@{k}' for k in [10,20,50] for m in METRICS]+['data_dir','run_dir']


def hms(seconds):
    seconds = int(seconds)
    return f'{seconds//3600}시간 {(seconds%3600)//60}분 {seconds%60}초'


def verify_topk(path):
    with (DATA/'test.csv').open() as f:
        expected_users = {r['user_id'] for r in csv.DictReader(f)}
    with (DATA/'item_stats.csv').open() as f:
        items = {r['item_id'] for r in csv.DictReader(f)}
    users, count, previous, rank, user_items = set(), 0, None, 0, set()
    with path.open() as f:
        for row in csv.DictReader(f):
            user = row['user_id']
            if user != previous:
                if previous is not None:
                    assert rank == 50
                assert user not in users
                users.add(user)
                previous, rank, user_items = user, 0, set()
            rank += 1
            assert int(row['rank']) == rank <= 50
            assert row['item_id'] in items and row['item_id'] not in user_items
            user_items.add(row['item_id'])
            count += 1
    assert rank == 50 and users == expected_users and count == len(expected_users)*50
    return {'users': len(users), 'rows': count, 'ranks_per_user': 50, 'all_expected_test_users': True,
            'catalogue_membership_verified': True, 'unique_recommendations_per_user': True}


def build():
    DEST.mkdir(parents=True, exist_ok=True)
    DOWNLOAD.mkdir(parents=True, exist_ok=True)
    for name in ['manifests','logs','provenance','config']:
        (DEST/name).mkdir(exist_ok=True)
    protocol = ROOT/'inputs/youngmin_protocol_only/youngmin/experiments/baby_products'
    protocol_dest = DEST/'provenance/youngmin_protocol'
    protocol_dest.mkdir(exist_ok=True)
    protocol_files = ['README.md','apply_methods.py','run_experiments.py','sources.json']
    for name in protocol_files:
        shutil.copyfile(protocol/name,protocol_dest/name)
    protocol_zip = next((ROOT.parent/'attachments').rglob('youngmin_protocol_only.zip'))
    with zipfile.ZipFile(protocol_zip) as reference:
        for name in protocol_files:
            assert reference.read('youngmin/experiments/baby_products/'+name) == (protocol/name).read_bytes()
        archive_entries = reference.namelist()
    write_json(DEST/'provenance/protocol-reference.json',{
        'reference_archive':'youngmin_protocol_only.zip','archive_sha256':sha(protocol_zip),
        'archive_entries':archive_entries,'referenced_files_sha256':{n:sha(protocol/n) for n in protocol_files},
        'rules_applied':['J = CoSeRec insert-only × SASRec','fixed method/coserec common backbone/evaluation code',
                         'seed 1; budget 5%; sub_frac 0; CPU; 300 epochs; eval_step 5; stopping_step 4',
                         'completed means successful evaluation, not a checkpoint or PID alone',
                         'retain manifests, provenance, logs and training-status; preserve original metric precision'],
        'dataset_override_from_user':'Use original attached CDS & Vinyl data; train=1305012; requested edits=65251, replacing the Baby Products counts in the reference.',
        'result_schema_source':'User-specified session folder and weights.json array keys. The ZIP README references session_D, but its actual result directory and weights.json are not included.'})
    raw, progress, current = status()
    generated = timestamp()
    complete = current == 'completed'
    raw_manifest = read_json(RUN/'manifest.json', {})
    training_logs = sorted((ROOT/'logs').glob('*training.log'))
    log_text = '\n'.join(p.read_text() for p in training_logs)
    validations = [(int(e),float(v)) for e,v in re.findall(r'epoch (\d+) evaluating \[time: [\d.]+s, valid_score: ([\d.]+)\]', log_text)]
    best_epoch, best_score = max(validations, key=lambda v:(v[1],v[0])) if validations else (None, None)
    if complete:
        best_epoch, best_score = raw_manifest['best_epoch'], raw_manifest['best_valid_score']
    observed_epoch = progress.get('current_epoch_zero_based', raw.get('last_completed_epoch_zero_based'))
    completed_epoch = progress.get('last_completed_epoch_zero_based', raw.get('last_completed_epoch_zero_based'))
    train_seconds = sum(float(x) for x in re.findall(r'epoch \d+ training \[time: ([\d.]+)s',log_text))
    valid_seconds = sum(float(x) for x in re.findall(r'epoch \d+ evaluating \[time: ([\d.]+)s',log_text))
    end = raw.get('finished_utc') if complete or current == 'failed' else generated
    wall_seconds = (datetime.fromisoformat(end)-datetime.fromisoformat(raw['started_utc'])).total_seconds()
    timing = {'generated_utc': generated, 'logged_training_seconds_all_attempts': train_seconds,
              'logged_validation_seconds_all_attempts': valid_seconds, 'wall_seconds_since_initial_start': wall_seconds,
              'initial_start_utc': raw['started_utc'], 'observed_or_finished_utc': end,
              'notes': 'Logged durations include replayed epochs 20 and 21 and exclude the unfinished current epoch. Wall time includes downtime; these are not continuous training times.'}
    write_json(DEST/'timing.json', timing)
    write_json(DEST/'training-status.json', {
        'session':'J', 'dataset':'amazon_cds_and_vinyl', 'state': current, 'generated_utc':generated,
        'planned':1, 'completed':int(complete), 'running':int(current=='running'),
        'failed':int(current=='failed'), 'interrupted':int(current=='interrupted'),
        'runs':{'coserec-5pct-SASRec-s1':{'backbone':'SASRec','state':current,
            'current_epoch_zero_based':observed_epoch, 'last_completed_epoch_zero_based':completed_epoch,
            'best_epoch_zero_based':best_epoch,'best_valid_ndcg20':best_score,
            'heartbeat_utc':raw.get('heartbeat_utc'), 'pid':raw.get('child_pid'),
            'final_test_available':complete, 'rng_continuation_limitation':True}},
        'raw_status':raw, 'resume_progress':progress})
    shutil.copyfile(RUN/'manifest.json', DEST/'manifests/SASRec.json')
    write_json(DEST/'manifests/SASRec.execution.json', {
        'backbone':'SASRec','state':current,'seed':1,'epochs_max':300,'eval_step':5,'stopping_step':4,
        'valid_metric':'NDCG@20','topk':50,'ks':[10,20,50], 'device':'cpu',
        'train_batch_size':2048,'eval_batch_size':4096,'export_batch':512,
        'best_epoch_zero_based':best_epoch,'best_valid_ndcg20':best_score,'resumed':True})
    for p in (ROOT/'logs').iterdir():
        if p.is_file() and 'session-package' not in p.name:
            shutil.copyfile(p, DEST/'logs'/p.name)
    for name in ['provenance.json','reuse_audit.json','input_audit.json','edit_validation.json','resolved_config.json',
                 'resolved_config_full.txt','checkpoint_audit.json','interruption_report.json','resume-1-loaded.json']:
        if (SOURCE/name).exists():
            shutil.copyfile(SOURCE/name, DEST/'provenance'/name)
    for pattern in ['resume-*-loaded.json','interruption-*.json']:
        for p in SOURCE.glob(pattern):
            shutil.copyfile(p,DEST/'provenance'/p.name)
    shutil.copyfile(CODE/'config/sasrec.yaml',DEST/'config/sasrec.yaml')
    shutil.copyfile(DATA/'meta.json',DEST/'data-meta.json')
    audit = read_json(SOURCE/'input_audit.json')
    data_hashes = {name:sha(DATA/name) for name in audit}
    assert all(data_hashes[name] == meta['sha256'] for name,meta in audit.items())
    write_json(DEST/'data-sha256.json',data_hashes)
    edited_sha = sha(RUN/'train_edited.csv')
    assert edited_sha == raw['edited_train_sha256']
    write_json(DEST/'edited-train-sha256.json',{'SASRec':{'local_path':str(RUN/'train_edited.csv'),
               'sha256':edited_sha,'bytes':(RUN/'train_edited.csv').stat().st_size,
               'n_train_before':1305012,'n_train_after':1370263,'edits_requested':65251,'edits_applied':65251}})

    # Never place a validation result or provisional checkpoint into final metrics/weights.
    weights, downloads, missing, row = [], [], [], {}
    final_csv = SOURCE/'coserec-5pct-SASRec-s1-test.csv'
    if complete:
        with final_csv.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows)==1
        row = rows[0]
        assert row['backbone']=='SASRec' and row['method']=='coserec' and row['seed']=='1'
        assert int(row['budget_requested']) == int(row['n_edits_actual']) == 65251
        assert int(row['n_train_before']) == 1305012 and int(row['n_train_after']) == 1370263
        assert int(row['best_epoch']) == int(best_epoch) and float(row['best_valid_score']) == float(best_score)
        assert Path(row['data_dir']).resolve() == DATA.resolve() and Path(row['run_dir']).resolve() == RUN.resolve()
        assert float(row['n_users_ranked']) == float(row['n_users_with_truth']) == 123876
        assert all(f'{m}@{k}' in row and row[f'{m}@{k}']!='' for k in [10,20,50] for m in METRICS)
        shutil.copyfile(final_csv,DEST/'metrics.csv')  # Preserve every original numeric character.
        assert sha(final_csv)==sha(DEST/'metrics.csv')
        restored = re.findall(r'restored the best validation epoch \((\d+)\) from ([^\r\n]+)',log_text)
        assert restored, 'No actual top-K checkpoint restoration evidence in the training log'
        epoch, filename = restored[-1]
        source_checkpoint = RUN/'recbole_ckpt'/filename
        assert int(epoch)==int(best_epoch)
        target_checkpoint = DOWNLOAD/'SASRec-best.pth'
        checkpoint_sha = stable_copy(source_checkpoint,target_checkpoint)
        info = checkpoint_info(target_checkpoint)
        assert info['epoch']==int(best_epoch) and info['best_valid_score']==float(best_score)
        assert info['seed']==1 and info['backbone']=='SASRec'
        weights = [{'backbone':'SASRec','checkpoint':source_checkpoint.name,
                    'bytes':target_checkpoint.stat().st_size,'sha256':checkpoint_sha,'local_path':str(source_checkpoint)}]
        downloads.append({'role':'top50_best_checkpoint','file':str(target_checkpoint),'source':str(source_checkpoint),
                          'sha256':checkpoint_sha,'bytes':target_checkpoint.stat().st_size,
                          'parts':split_if_large(target_checkpoint)})
        write_json(DEST/'weights-verification.json',dict(info, verified_top50_restore_log=True,
                   restored_filename=filename, restored_epoch=int(epoch), manifest_best_epoch=best_epoch,
                   downloaded_checkpoint_sha256=checkpoint_sha))
        topk = DOWNLOAD/'SASRec-topk.csv'
        if not topk.exists():
            os.link(RUN/'topk.csv',topk)
        else:
            assert sha(topk)==sha(RUN/'topk.csv')
        verification = verify_topk(topk)
        verification.update(sha256=sha(topk),bytes=topk.stat().st_size)
        write_json(DEST/'topk-verification.json',verification)
        zipped_topk = DOWNLOAD/'SASRec-topk.csv.gz'
        with topk.open('rb') as original, zipped_topk.open('wb') as dest:
            with gzip.GzipFile(fileobj=dest,mode='wb',mtime=0) as gz:
                shutil.copyfileobj(original,gz)
        downloads.append({'role':'top50','file':str(topk), 'sha256':verification['sha256'],
                          'bytes':verification['bytes'],'gzip':str(zipped_topk),'gzip_sha256':sha(zipped_topk),
                          'parts':split_if_large(zipped_topk)})
    else:
        with (DEST/'metrics.csv').open('w',newline='') as f:
            csv.writer(f).writerow(metric_header())
        missing = ['SASRec 최종 테스트 결과(완료된 백본 0개; metrics.csv는 헤더만 포함)',
                   '최종 topk.csv(학습 종료 후 생성)',
                   'Top-50 생성에 실제 사용된 최적 가중치의 확정 기록(weights.json은 현재 빈 배열)']
        source_checkpoint = RUN/'recbole_ckpt/resumed-best.pth'
        if source_checkpoint.exists():
            target = DOWNLOAD/'SASRec-provisional-best.pth'
            fingerprint = stable_copy(source_checkpoint,target)
            info = checkpoint_info(target)
            provisional = [{'backbone':'SASRec','checkpoint':source_checkpoint.name,
                            'bytes':target.stat().st_size,'sha256':fingerprint,'local_path':str(source_checkpoint)}]
            write_json(DEST/'provisional-weights.json',provisional)
            write_json(DEST/'provisional-checkpoint-info.json',info)
            downloads.append({'role':'provisional_validation_best_not_used_for_top50_yet','file':str(target),
                              'source':str(source_checkpoint),'sha256':fingerprint,'bytes':target.stat().st_size,
                              'checkpoint_epoch_zero_based':info['epoch'],'parts':split_if_large(target)})
    write_json(DEST/'weights.json',weights)
    write_json(DEST/'artifacts.json',downloads)
    write_json(DEST/'missing-files.json',missing)
    download_lines = ['# 담당 J 별도 다운로드와 복원', '',
                      '현재 상태: '+current+'. provisional 파일은 최종 Top-50에 사용한 파일로 확정된 것이 아닙니다.', '',
                      '[결과 폴더 ZIP]('+str(DOWNLOAD/'session_J.zip')+')', '']
    for item in downloads:
        file = Path(item['file'])
        download_lines += [f'## {item["role"]}', '', f'[전체 파일: {file.name}]({file})', '',
                           f'전체 SHA-256: `{item["sha256"]}`', '']
        for part in item.get('parts',[]):
            p = Path(part['file'])
            download_lines.append(f'- [{p.name}]({p}) · {part["bytes"]} bytes · SHA-256 `{part["sha256"]}`')
        if item.get('parts'):
            split_name = Path(item.get('gzip',item['file'])).name
            split_hash = item.get('gzip_sha256',item['sha256'])
            download_lines += ['', '모든 분할본을 같은 디렉터리에 받은 뒤 실행합니다.', '', '```sh',
                               f'cat {split_name}.part-* > {split_name}', f'sha256sum {split_name}', '```',
                               '',f'복원 파일의 기대 해시: `{split_hash}`', '']
        if item.get('gzip'):
            download_lines += [f'[압축 Top-50]({item["gzip"]})', '',
                               '```sh', 'gzip -dc SASRec-topk.csv.gz > SASRec-topk.csv', '```', '']
    (DEST/'DOWNLOADS.md').write_text('\n'.join(download_lines)+'\n')
    metric_values = [row.get(f'{m}@20','미생성') for m in ['recall','ndcg','arp','aplt','gini','coverage','tail_recall']]
    label = {'completed':'완료','running':'진행 중','failed':'실패','interrupted':'중단'}.get(current,current)
    artifact_text = '\n'.join(f'- `{d["role"]}`: `{d["file"]}` (SHA-256 `{d["sha256"]}`)' for d in downloads) or '- 아직 없음'
    missing_text = '\n'.join('- '+s for s in missing) or '- 필수 최종 결과 누락 없음'
    readme = f'''# CDS & Vinyl · 담당 J · CoSeRec 삽입 전용 × SASRec

상태: **{label}**. 정리 시각(KST): {datetime.fromisoformat(generated).astimezone(ZoneInfo('Asia/Seoul')).isoformat()}. 완료 {int(complete)} / 진행 {int(current=='running')} / 실패 {int(current=='failed')} / 중단 {int(current=='interrupted')}건.
현재 epoch {observed_epoch}, 마지막 완료 epoch {completed_epoch}. 모든 epoch는 0부터 번호를 부여합니다.
테스트 결과는 학습·Top-50 내보내기·최종 평가가 모두 성공한 백본만 포함합니다.

## 최종 테스트 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Gini@20 | Coverage@20 | Tail Recall@20 |
|---|---|---|---|---|---|---|---|---|
| SASRec | {label} | {' | '.join(metric_values)} |

`metrics.csv`는 완료 시 원래 최종 테스트 CSV를 바이트 그대로 복사합니다. K=10·20·50의 Recall, NDCG, ARP, APLT, Tail Recall, Tail Recall Support, Gini, Coverage 및 사용자 수를 원래 정밀도로 보존합니다.

## 모델 선택과 소요 시간

| 백본 | {'최종' if complete else '현재까지'} 최적 epoch (0-based) | 검증 NDCG@20 |
|---|---|---|
| SASRec | {best_epoch} | {best_score} |

학습 로그에 완료 기록된 실제 학습 시간 합계는 {hms(train_seconds)}, 검증 시간 합계는 {hms(valid_seconds)}입니다. 진행 중 epoch는 이 합계에서 제외됩니다.
최초 시작 이후 {'완료' if complete else '현재'}까지 경과 시간은 {hms(wall_seconds)}이며 중단·대기 시간을 포함합니다. 세부 초 단위 값은 `timing.json`에 있습니다.
첫 실행은 epoch 21까지 로그가 남았지만 중단됐고, 저장된 epoch 19에서 재개해 epoch 20·21을 다시 계산했습니다. 실제 학습 시간 합계에는 이 재계산을 포함합니다.

## 실험 조건

- 담당 J 한 건만 실행: CoSeRec `--sub_frac 0` × SASRec, 신규 1 / 기존 완료 결과 재사용 0.
- 원본 train 1,305,012행, valid/test 각각 123,876행, item_stats 89,370개. 분할과 인기도 원본 유지.
- 편집 요청/적용 65,251건 전부 삽입, 제거·치환 0건. 학습 train 1,370,263행. `budget_frac=0.05`, seed 1.
- cooccurrence cosine, 이웃 20개, history_length 가중치, adjacent timestamp. 원래 브랜치 편집 코드 사용.
- CPU, seed 1, 전체 학습 기준 최대 300 epochs, eval_step=5, stopping_step=4, 검증 NDCG@20으로 모델 선택.
- SASRec YAML 그대로: train batch 2048, eval batch 4096, export batch 512, history length 50. Top-50, 테스트 K=10/20/50.
- 공통 코드: 첨부 method/coserec의 run_backbone.py, evaluate.py, config/sasrec.yaml. 선언 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`; ZIP에 Git 객체가 없어 커밋 신원 독립 확인은 불가하며 파일 해시를 보존했습니다.
- 고정 소스는 수정하지 않았습니다. 외부 복구 래퍼가 RecBole의 원래 resume_checkpoint와 Trainer.fit을 연결했습니다.
- 최초 체크포인트에 RNG 상태가 없어 최초 재개 난수 흐름이 중단 없는 실행과 같다고 보장할 수 없습니다. 이후 epoch 복구 파일은 RNG·로더 generator·옵티마이저·조기 종료 상태를 보존합니다.

## 가중치와 Top-50 보관 위치

실제 실행 디렉터리: `{RUN}`. `weights.json`은 JSON 배열이고 항목 키는 backbone, checkpoint, bytes, sha256, local_path입니다.
완료 전에는 아직 Top-50에 사용한 파일이 없으므로 이 배열은 비웁니다. 진행 중 최적 가중치는 `provisional-weights.json`에 구분합니다.
완료 시 학습 로그의 실제 best-checkpoint 복원 메시지, 체크포인트 epoch·검증 점수, manifest를 대조해 `weights-verification.json`에 기록합니다.
실제 `.pth`와 `topk.csv`는 이 결과 ZIP에 넣지 않고 다음 위치에 별도 보존합니다.

{artifact_text}

32 MiB를 넘는 다운로드 파일은 전체 파일과 20 MiB 분할본을 함께 제공합니다. 파일별 크기·SHA-256·분할 목록은 `artifacts.json`에 있습니다.
직접 다운로드 링크와 파일별 복원 명령은 [DOWNLOADS.md](DOWNLOADS.md)에 있습니다.
분할본을 같은 디렉터리에 두고 `cat 파일명.part-* > 파일명`으로 복원한 뒤 `sha256sum 파일명`을 기록된 전체 해시와 비교합니다.
압축된 Top-50은 `gzip -dc SASRec-topk.csv.gz > SASRec-topk.csv`로 복원합니다. 최종 CSV의 해시는 `topk-verification.json`에 기록합니다.

## 파일 상태와 형식 근거

{missing_text}

`youngmin_protocol_only.zip`의 README.md, apply_methods.py, run_experiments.py, sources.json을 프로토콜 기준으로 참고했습니다. 원본 네 파일과 SHA-256·적용 규칙은 `provenance/youngmin_protocol/` 및 `provenance/protocol-reference.json`에 보존합니다.
프로토콜의 Baby Products 데이터 건수는 이번 사용자 요청에 따라 CDS & Vinyl 원본 건수로 대체했습니다. README가 가리키는 session_D 실제 결과 디렉터리와 weights.json은 해당 ZIP에 포함되어 있지 않아, 결과 파일 구조와 JSON 배열 키는 사용자가 명시한 형식으로 맞췄습니다. 현재 작업공간에는 해당 Git 체크아웃이 없으므로 브랜치에 커밋한 결과는 아닙니다.
`manifests/`는 실제 manifest와 실행 설정, `logs/`는 실제 두 실행의 로그, `provenance/`는 원본 출처·복원·설정 검증 기록입니다. `data-meta.json`은 원본 meta.json의 바이트 복사본입니다.
현재 상태는 실제 프로세스 생존과 파일을 함께 확인한 스냅샷입니다. 자동 정리 감시자가 학습 중에는 epoch 단위로 갱신하고 최종 평가 성공 시 최종 ZIP·별도 파일을 생성합니다. 환경 자체가 종료되면 감시자도 중단될 수 있습니다.
'''
    (DEST/'README.md').write_text(readme)
    shutil.copyfile(Path(__file__), DEST/'provenance/organize_session_j.py')
    checksums = {str(p.relative_to(DEST)):sha(p) for p in sorted(DEST.rglob('*')) if p.is_file() and p.name!='checksums.json'}
    write_json(DEST/'checksums.json',checksums)
    archive = DOWNLOAD/'session_J.zip'
    temp = archive.with_suffix('.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(DEST.rglob('*')):
            if p.is_file():
                z.write(p,str(Path('experiments/amazon_cds_and_vinyl/results/session_J')/p.relative_to(DEST)))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        assert all(not n.endswith(('.pth','topk.csv')) for n in z.namelist())
    temp.replace(archive)
    print(json.dumps({'state':current,'folder':str(DEST),'zip':str(archive),'zip_bytes':archive.stat().st_size,
                      'completed_rows':int(complete),'best_epoch':best_epoch,'best_valid_ndcg20':best_score},ensure_ascii=False),flush=True)


def watch():
    lock = (ROOT/'session-package.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous = None
    while True:
        raw, progress, current = status()
        signature = (current,progress.get('last_completed_epoch_zero_based'),progress.get('best_valid_score'))
        if signature != previous:
            result = subprocess.run([sys.executable,str(Path(__file__).resolve()),'--once'])
            write_json(ROOT/'packaging-status.json',{'pid':os.getpid(),'updated_utc':timestamp(),
                       'state':current,'last_build_exit_code':result.returncode,'signature':list(signature),
                       'destination':str(DEST),'zip':str(DOWNLOAD/'session_J.zip')})
            if result.returncode == 0:
                previous = signature
                if current in ['completed','failed','interrupted','incomplete'] and status()[2] == current:
                    return
        time.sleep(30)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--once',action='store_true')
    parser.add_argument('--watch',action='store_true')
    args = parser.parse_args()
    if args.watch:
        watch()
    else:
        with (ROOT/'session-package-build.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            build()
