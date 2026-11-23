"""Build the requested session_E snapshot and separate binary downloads."""
import csv
import datetime as dt
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import zipfile
from zoneinfo import ZoneInfo

B = Path(__file__).resolve().parent
ROOT = Path('/workspace')
OUT = ROOT / 'experiments/amazon_cds_and_vinyl/results/session_E'
DOWNLOAD = ROOT / 'downloads/session_E'
DATA = B / 'inputs_CDs_and_Vinyl_benchmark_data/amazon_cds_and_vinyl'
SHARED = B / 'interventions/uniform_prune-s1/train_edited.csv'

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str)+'\n')

def read(path):
    return json.loads(path.read_text())

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()

def preserve(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        os.link(source, target)
    assert sha(source) == sha(target), target
    return {'file':str(target), 'bytes':target.stat().st_size, 'sha256':sha(target)}

def inspect_checkpoint(path):
    sys.path.insert(0, str(B / 'inputs_method-coserec_code_only/method_coserec/src'))
    import _compat
    import torch
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    return {'epoch_zero_based':int(ckpt['epoch']),
            'best_valid_score':float(ckpt['best_valid_score']),
            'model':ckpt['config']['model'], 'seed':ckpt['config']['seed'],
            'checkpoint_keys':list(ckpt)}

def alive(pid, needle):
    try:
        cmd = Path(f'/proc/{pid}/cmdline').read_bytes().decode().replace('\x00',' ')
        return needle in cmd
    except FileNotFoundError:
        return False

def duration(entry, complete=False):
    end = entry.get('finished_at') if complete else entry.get('heartbeat_at')
    if not end or not entry.get('started_at'): return None
    return (dt.datetime.fromisoformat(end)-dt.datetime.fromisoformat(entry['started_at'])).total_seconds()

def human(seconds):
    if seconds is None: return '확인 불가'
    return f'{int(seconds//3600)}시간 {int(seconds%3600//60)}분 {seconds%60:.3f}초'

def main():
    DOWNLOAD.mkdir(parents=True, exist_ok=True)
    lock = (B / 'organize-session.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ['manifests','logs','protocol','config','recovery']:
        (OUT / sub).mkdir(exist_ok=True)
    status = read(B / 'training-status.json')
    snapshot_at = dt.datetime.now(dt.timezone.utc)
    snapshot_local = snapshot_at.astimezone(ZoneInfo('Asia/Seoul')).isoformat()
    observation = {'observed_at':snapshot_at.isoformat(), 'local_time':snapshot_local,
                   'runner_alive':alive(status['runner_pid'],'lightgcn.py'), 'runs':{}}
    states = {}
    missing = []
    for model, entry in status['runs'].items():
        running = alive(entry.get('pid',-1),'backbone.py')
        state = entry['state']
        if state in ['training_and_export','test_evaluation'] and not running:
            state = 'interrupted_process_missing'
        states[model] = state
        observation['runs'][model]={'recorded_state':entry['state'],'observed_state':state,
                                    'process_matches':running,'pid':entry.get('pid'),
                                    'heartbeat_at':entry.get('heartbeat_at')}
    dump(OUT / 'process-observation.json',observation)
    shutil.copy2(B / 'training-status.json',OUT / 'training-status.json')
    shutil.copy2(DATA / 'meta.json',OUT / 'data-meta.json')
    audit = read(B / 'data-audit.json')
    for name, info in audit.items(): assert sha(DATA / name)==info['sha256'], name
    dump(OUT / 'data-sha256.json',{name:dict(info,local_path=str(DATA/name)) for name,info in audit.items()})
    shared_hash = sha(SHARED)
    edited={'algorithm':'sha256','shared_file':str(SHARED),'sha256':shared_hash,
            'bytes':SHARED.stat().st_size,'n_train_before':1305012,'n_train_after':1239761,
            'budget_frac':0.05,'budget_requested':65251,'n_edits_actual':65251,'backbones':{}}
    for model in ['BPR','LightGCN']:
        run=B/'runs'/f'uniform_prune-5pct-{model}-s1'
        assert sha(run/'train_edited.csv')==shared_hash
        edited['backbones'][model]={'local_path':str(run/'train_edited.csv'),'sha256':shared_hash}
        shutil.copy2(run/'manifest.json',OUT/'manifests'/f'{model}.json')
        for suffix in ['.log','-evaluate.log']:
            p=B/'logs'/f'{model}{suffix}'
            if p.exists(): shutil.copy2(p,OUT/'logs'/p.name)
            elif suffix=='-evaluate.log': missing.append(f'{model}: 최종 테스트 평가 로그 없음 ({states[model]}).')
    dump(OUT/'edited-train-sha256.json',edited)
    for p in (B/'logs').glob('*'):
        if p.is_file() and p.name not in ['BPR.log','LightGCN.log','BPR-evaluate.log','LightGCN-evaluate.log']:
            shutil.copy2(p,OUT/'logs'/p.name)
    for attempt in sorted((B/'attempts').glob('LightGCN-*')):
        dest=OUT/'logs'/attempt.name;dest.mkdir(exist_ok=True)
        for p in attempt.glob('*'):
            if p.is_file() and p.suffix in ['.log','.json']:shutil.copy2(p,dest/p.name)
        if (attempt/'run/manifest.json').exists():shutil.copy2(attempt/'run/manifest.json',OUT/'manifests'/f'{attempt.name}.json')
    protocol=B/'inputs_youngmin_protocol_only/youngmin/experiments/baby_products'
    for p in protocol.iterdir():
        if p.is_file():shutil.copy2(p,OUT/'protocol'/p.name)
    for model in ['bpr','lightgcn']:
        shutil.copy2(B/'inputs_method-coserec_code_only/method_coserec/config'/f'{model}.yaml',OUT/'config'/f'{model}.yaml')
    for name in ['provenance.json','environment-freeze.txt','resolved-configs.json','checkpoint-inspection.json']:
        if (B/name).exists():shutil.copy2(B/name,OUT/name)
    for name in ['interruption-report.json','restart-report.json','resume-report.json','resume_backbone.py','resume_lightgcn.py','restart_lightgcn.py','watch_task_e.py','run_task_e.py','organize_session_e.py']:
        if (B/name).exists():shutil.copy2(B/name,OUT/'recovery'/name)
    light_run=B/'runs/uniform_prune-5pct-LightGCN-s1'
    for name in ['resume-runtime.json','recovery-state.json']:
        if (light_run/name).exists():shutil.copy2(light_run/name,OUT/'recovery'/name)
    rows=[];header=None;weights=[];checks={};downloads=[]
    for model in ['BPR','LightGCN']:
        run=B/'runs'/f'uniform_prune-5pct-{model}-s1'
        result=B/'results'/f'uniform_prune-5pct-{model}-s1.csv'
        if states[model]!='completed':
            missing.append(f'{model}: 완료된 최종 테스트 CSV와 Top-50이 없어 metrics.csv와 weights.json의 완료 항목에서 제외.')
            continue
        assert result.exists() and (run/'topk.csv').exists()
        with result.open(newline='') as f:
            reader=csv.DictReader(f)
            if header is None:header=reader.fieldnames
            assert header==reader.fieldnames
            records=list(reader);assert len(records)==1
            rows+=records
        manifest=read(run/'manifest.json')
        log=(B/'logs'/f'{model}.log').read_text()
        matches=re.findall(r'restored the best validation epoch \((\d+)\) from (.+\.pth)',log)
        assert matches, 'No best-checkpoint restoration evidence'
        epoch,name=matches[-1];pth=run/'recbole_ckpt'/name
        inspected=inspect_checkpoint(pth)
        assert inspected['epoch_zero_based']==int(epoch)==manifest['best_epoch']
        assert inspected['best_valid_score']==manifest['best_valid_score']
        assert inspected['model']==model and inspected['seed']==1
        entry={'backbone':model,'checkpoint':name,'bytes':pth.stat().st_size,
               'sha256':sha(pth),'local_path':str(pth)}
        weights.append(entry)
        download=preserve(pth,DOWNLOAD/'weights'/model/name)
        downloads.append(dict(download,backbone=model,kind='selected_best_weights',used_for_top50=True))
        topk=run/'topk.csv';digest=sha(topk)
        count=0;users=0;last_user=None;expected_rank=1
        with topk.open(newline='') as f:
            reader=csv.reader(f);assert next(reader)==['user_id','rank','item_id']
            for user,rank,item in reader:
                if user!=last_user:
                    assert last_user is None or expected_rank==51
                    users+=1;last_user=user;expected_rank=1
                assert int(rank)==expected_rank;expected_rank+=1;count+=1
        assert count==123876*50 and users==123876 and expected_rank==51
        gz=B/'delivery'/model/'topk.csv.gz'
        target=DOWNLOAD/f'{model}-topk.csv.gz'
        if gz.exists():
            h=hashlib.sha256()
            with gzip.open(gz,'rb') as f:
                for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
            assert h.hexdigest()==digest
            if not target.exists():os.link(gz,target)
        elif not target.exists():
            temp=target.with_suffix('.writing.gz')
            with topk.open('rb') as src,gzip.open(temp,'wb') as dst:shutil.copyfileobj(src,dst)
            temp.replace(target)
        downloads.append({'backbone':model,'kind':'top50','file':str(target),'bytes':target.stat().st_size,
                          'sha256':sha(target),'uncompressed_csv_sha256':digest,'uncompressed_csv_bytes':topk.stat().st_size,
                          'original_local_path':str(topk),'rows':count,'users':users})
        checks[model]={'checkpoint':inspected,'log_restoration_epoch_zero_based':int(epoch),
                       'restoration_log_line':f'restored the best validation epoch ({epoch}) from {name}',
                       'top50_rows_verified':count,'top50_users_verified':users,
                       'top50_sha256':digest,'compressed_top50_matches_original':True}
    assert rows,'No completed results'
    if len(rows)==1:
        shutil.copy2(B/'results'/f"uniform_prune-5pct-{rows[0]['backbone']}-s1.csv",OUT/'metrics.csv')
    else:
        with (OUT/'metrics.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=header,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    dump(OUT/'weights.json',weights)
    dump(OUT/'checkpoint-verification.json',checks)
    incomplete=[]
    for attempt in sorted((B/'attempts').glob('LightGCN-*')):
        for pth in (attempt/'run/recbole_ckpt').glob('*.pth'):
            info=preserve(pth,DOWNLOAD/'interrupted-weights'/attempt.name/pth.name)
            item=dict(info,backbone='LightGCN',checkpoint=pth.name,original_local_path=str(pth),
                      used_for_top50=False,status='interrupted_not_final')
            incomplete.append(item);downloads.append(item)
    dump(OUT/'interrupted-weights.json',incomplete)
    dump(OUT/'downloads.json',{'generated_at':snapshot_at.isoformat(),'files':downloads,
                              'split_required':False,'reason':'Local downloadable files created successfully; no file-size rejection was encountered.'})
    timings={m:{'seconds':duration(e,states[m]=='completed'),
                'meaning':'completed wall time including export and final test' if states[m]=='completed' else 'active window lower bound through last heartbeat; excludes unobserved downtime'}
             for m,e in status['runs'].items()}
    timings['interrupted_attempts']=[{'attempt':i+1,'seconds_lower_bound':duration(e),'start':e.get('started_at'),'last_heartbeat':e.get('heartbeat_at')}
                                    for i,e in enumerate(status.get('attempt_history',[]))]
    dump(OUT/'timings.json',timings)
    state_lines=[]
    for model in ['BPR','LightGCN']:
        entry=status['runs'][model]
        if states[model]=='completed':
            m=read(OUT/'manifests'/f'{model}.json')
            state_lines.append(f"| {model} | 완료 | {m['best_epoch']} | {m['best_valid_score']} | {human(timings[model]['seconds'])} |")
        else:
            runtime=read(light_run/'resume-runtime.json') if (light_run/'resume-runtime.json').exists() else {}
            label='진행 중' if observation['runs'][model]['process_matches'] else '중단'
            state_lines.append(f"| {model} | {label} (시도 {entry.get('attempt','?')}) | 미확정; 복구 원본 epoch {runtime.get('source_epoch_zero_based','?')} | 복구 원본 {runtime.get('best_valid_score','?')} (최종 아님) | {human(timings[model]['seconds'])} 이상 |")
    columns=['recall@20','ndcg@20','arp@20','aplt@20','tail_recall@20','tail_recall_support@20','gini@20','coverage@20']
    metric_lines=['| backbone | '+' | '.join(columns)+' |','|---|'+'---:|'*len(columns)]
    for row in rows:metric_lines.append('| '+row['backbone']+' | '+' | '.join(row[c] for c in columns)+' |')
    weight_lines=[f"- {w['backbone']}: `{w['local_path']}` ({w['bytes']:,} bytes, SHA-256 `{w['sha256']}`)." for w in weights]
    history_lines=[f"- LightGCN 시도 {e['attempt']}: 마지막 heartbeat까지 {human(e['seconds_lower_bound'])} 이상. 종료 시각·원인 미확정." for e in timings['interrupted_attempts']]
    if states['LightGCN']=='completed':
        light_manifest=read(OUT/'manifests/LightGCN.json')
        light_log=(B/'logs/LightGCN.log').read_text()
        stopped=re.findall(r'epoch (\d+) evaluating',light_log)
        light_selection_text=f"LightGCN은 epoch {stopped[-1]}까지 학습한 뒤 최적 epoch {light_manifest['best_epoch']} 가중치를 복원해 Top-50을 생성하고 최종 테스트를 완료했다."
    else:
        light_selection_text='진행 중인 LightGCN의 최적 epoch는 아직 확정되지 않았다.'
    text=f'''# CDS & Vinyl · session E · uniform_prune

스냅샷: {snapshot_local} (Asia/Seoul). 완료 {sum(s=='completed' for s in states.values())}/2, 진행 {sum(v['process_matches'] for v in observation['runs'].values())}/2. 과거 LightGCN 중단 시도는 별도 보존했다. 프로세스가 없는 상태를 진행 중으로 간주하지 않는다.

## 상태와 모델 선택

| backbone | 상태 | 최적 epoch (0부터 시작) | 검증 NDCG@20 | 소요 시간 |
|---|---|---:|---:|---|
{chr(10).join(state_lines)}

완료된 백본만 최종 테스트 결과에 포함한다. BPR은 epoch 194까지 학습한 뒤 epoch 169 가중치를 복원해 Top-50을 생성했다. {light_selection_text} `training-status.json`은 실제 실행 큐 기록의 원본 사본이며 `process-observation.json`은 패키징 시점의 프로세스 확인 결과다.

## 최종 테스트 @20

{chr(10).join(metric_lines)}

`metrics.csv`에는 완료된 백본의 K=10·20·50 전체 지표·지원 수·기존 메타데이터 열을 그대로 보관했다. 원본 CSV의 숫자 문자열을 유지했고 반올림하거나 재평가하지 않았다. Coverage·Gini·ARP·APLT와 tail 지표는 원본 `item_stats.csv`를 기준으로 한 고정 평가 코드의 출력이다.

## 실험 조건

- 담당 E: uniform_prune × BPR, LightGCN. 최초 신규 학습 2건, 첨부 기존 CDS 결과 재사용 0건. 이번 정리는 완료된 백본의 기존 결과·가중치를 사용하며 재학습·재평가하지 않는다.
- 첨부 CDS & Vinyl 원본 train 1,305,012행, valid/test 각각 123,876행, item_stats 89,370행. 분할은 `leave_last_out_given`. 원본 파일과 해시가 일치함을 재확인했다.
- seed 1, `--budget_frac 0.05`: 요청 65,251건 / 실제 제거 65,251건 / 편집 후 1,239,761행. yeji `src/interventions/uniform_prune.py`를 한 번 실행한 train을 두 백본이 공유한다.
- 공통 학습·평가: 첨부 CoSeRec `src/run_backbone.py`, `src/evaluate.py`, `config/bpr.yaml`, `config/lightgcn.yaml`. CPU, seed 1, 최대 300 epochs, `eval_step=5`, `stopping_step=4`, 검증 NDCG@20, Top-50, 최종 K=10·20·50. train batch 2048, eval batch 4096, embedding 64, learning rate 0.001. LightGCN 2 layers. CPU 스레드 4. 배치·데이터·검증 범위를 줄이지 않았다.
- 고정 커밋 선언: yeji `9a6af506111f0dec3421f71347b54ed6cbe58610`, method/coserec `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`. 첨부 ZIP에 Git 이력이 없어 커밋은 `sources.json`의 선언이며, 사용 소스의 SHA-256은 `provenance.json`에 보관했다.

## 중단·복구와 비교상의 한계

{chr(10).join(history_lines)}

시도 3은 가장 진행된 호환 체크포인트(시도 1, epoch 24, 검증 0.0235)를 복원해 epoch 25부터 재개했다. 시도 2의 epoch 20~23 진행분을 최종 결과로 사용하지 않는다. 고정 소스 파일은 바꾸지 않고 `recovery/resume_backbone.py`가 동일한 고정 진입점을 실행하며 모델·옵티마이저·epoch·검증 최적값·조기 종료 상태를 복원했다. 복구 이후 매 epoch 복구 상태와 난수 상태를 원자적으로 저장했다.

**기존 체크포인트에는 난수 상태가 없다. 따라서 이번 LightGCN 복구의 확률적 학습 순서는 중단 없는 단일 실행과 완전히 같지 않다.** seed와 하이퍼파라미터는 유지했으며 이 차이는 숨기지 않고 manifest·복구 보고서에 기록했다. 최종 LightGCN 결과에도 이 복구 이력을 함께 보고한다.

시간은 `timings.json`에 초 단위로 보관했다. 완료 시간은 학습·추천 추출·최종 평가를 포함한 실행 시각 차이다. 중단 시도의 시간은 마지막 heartbeat까지의 하한으로, 환경 중단 후 대기 시간을 학습 시간에 포함하지 않는다. 원본 RecBole 로그 시각은 당시 환경의 시간대(+08:00)이며 큐 JSON의 ISO 시각은 UTC다.

## 가중치와 Top-50 보관

`weights.json`은 JSON 배열이며 항목 키는 정확히 `backbone`, `checkpoint`, `bytes`, `sha256`, `local_path`다. 완료된 Top-50을 실제 생성한 최적 `.pth`만 포함한다. 로그의 최적 가중치 복원 메시지, manifest, 실제 torch 체크포인트의 epoch·검증값·seed·backbone을 대조했다. `checkpoint-verification.json`에 증거를 보관했다.

{chr(10).join(weight_lines)}

별도 다운로드는 `/workspace/downloads/session_E/` 아래에 있다. `downloads.json`에 실제 파일 위치·크기·SHA-256을 기록했다. 완료된 최적 가중치는 `weights/`, Top-50은 `<backbone>-topk.csv.gz`다. 원본 `.pth`와 원본 `topk.csv`도 실행 폴더에 그대로 남아 있다. 완료되지 않은 LightGCN 시도 1·2 가중치는 `interrupted-weights/`에 별도 보존하며 최종 Top-50용 가중치로 표시하지 않는다. 현재 시도의 추가 복구 상태는 `{light_run}/last-training-state.pt`에 epoch 종료 후 생성된다.

파일 크기 제한 거부 없이 별도 다운로드 파일을 만들었으므로 분할하지 않았다. Top-50 복원은 `gzip -dk BPR-topk.csv.gz`이며, 복원한 CSV의 해시는 `downloads.json`의 `uncompressed_csv_sha256`과 대조한다. `.pth`는 압축하지 않은 원본 바이너리다.

## 파일 구성과 누락

- `README.md`, `metrics.csv`, `weights.json`, `manifests/`, `logs/`, `training-status.json`: 결과와 실제 실행 증거.
- `data-meta.json`: 원본 meta.json의 바이트 동일 사본. `data-sha256.json`: 원본 입력 해시·크기·행 수. `edited-train-sha256.json`: 실제 공유 편집 train 및 두 백본 입력 해시.
- `protocol/`: 첨부 `youngmin_protocol_only`의 README·실행 스크립트·sources.json. `config/`: 사용한 고정 YAML. `recovery/`: 중단·재시작·체크포인트 복구 보고서와 실행 래퍼.
- 결과 ZIP은 작은 결과 폴더만 담고 실제 `.pth`와 Top-50은 별도 다운로드로 유지한다.

{chr(10).join('- '+m for m in missing)}
- 첨부 protocol-only ZIP에는 실제 `experiments/baby_products/results/session_D/` 폴더와 weights.json 예시가 없다. 요청한 구조와 정확한 weights 키 형식을 적용했다.
- 작업공간에 youngmin Git 체크아웃이 없으므로 브랜치에 커밋·푸시한 상태가 아니다. 이 폴더를 youngmin 브랜치의 `experiments/amazon_cds_and_vinyl/results/session_E/`로 복사하면 된다.

## 자동 갱신·알림

LightGCN 평가가 성공하거나 실행 큐 종료를 감지하면 이 정리 스크립트를 다시 실행해 결과 폴더와 ZIP을 갱신하도록 연결했다. 환경 안의 감시는 프로세스 종료를 확인하며, 환경 전체가 중단되면 감시도 함께 멈출 수 있다. 별도의 조건 알림은 1시간 간격으로 상태·접근 가능 여부를 확인한다. 즉시 알림을 보장하지 않는다. 정상 진행 중에는 불필요한 알림을 보내지 않는다.
'''
    (OUT/'README.md').write_text(text)
    sums=[]
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and p.name!='SHA256SUMS':sums.append(sha(p)+'  '+str(p.relative_to(OUT)))
    (OUT/'SHA256SUMS').write_text('\n'.join(sums)+'\n')
    zipped=DOWNLOAD/'session_E_results.zip';temporary=zipped.with_suffix('.writing.zip')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(temporary) as z:assert z.testzip() is None
    temporary.replace(zipped)
    dump(DOWNLOAD/'session_E_results.zip.sha256.json',{'file':zipped.name,'bytes':zipped.stat().st_size,'sha256':sha(zipped)})
    print(json.dumps({'folder':str(OUT),'zip':str(zipped),'completed':[r['backbone'] for r in rows],
                      'states':states,'weight_count':len(weights),'download_count':len(downloads)},ensure_ascii=False))

if __name__=='__main__': main()
