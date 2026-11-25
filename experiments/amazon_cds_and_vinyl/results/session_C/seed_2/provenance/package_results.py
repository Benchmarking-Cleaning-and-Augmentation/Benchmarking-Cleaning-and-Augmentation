"""Refresh seed-specific session_C reports; raw weights/topk are kept outside ZIPs."""
import csv
import datetime as dt
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

BASE=Path(__file__).resolve().parent;ROOT=BASE.parent
SESSION=Path('/workspace/experiments/amazon_cds_and_vinyl/results/session_C')
DOWNLOAD=Path('/workspace/downloads/session_C')
DATA=Path('/workspace/inputs/CDs_and_Vinyl_benchmark_data/amazon_cds_and_vinyl')

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+'\n')
def clone(src,dst):
    if dst.exists():assert sha(src)==sha(dst),dst
    else:dst.hardlink_to(src)
def split(group,p):
    parts=[]
    with p.open('rb') as f:
        i=1
        while block:=f.read(25*1024*1024):
            target=p.with_name(f'{p.name}.part{i:03d}');target.write_bytes(block)
            parts.append({'file':target.name,'bytes':len(block),'sha256':hashlib.sha256(block).hexdigest(),'local_path':str(target)});i+=1
    return {'group':group,'file':p.name,'local_path':str(p),'bytes':p.stat().st_size,'sha256':sha(p),'parts':parts}

def main():
    state=json.loads((BASE/'training-status.json').read_text())
    preservation=json.loads((BASE/'seed1-preservation.json').read_text())
    assert all(sha(Path(path))==h for path,h in preservation.items()),'Seed 1 protected files changed'
    inventory=json.loads((ROOT/'input_inventory.json').read_text())
    assert all(sha(DATA/name)==v['sha256'] for name,v in inventory.items()),'Original data changed'
    with (ROOT/'results/BPR_test.csv').open(newline='') as f:fields=csv.DictReader(f).fieldnames
    all_rows=[]
    for model in ['BPR','LightGCN']:
        with (ROOT/'results'/f'{model}_test.csv').open(newline='') as f:all_rows.extend(csv.DictReader(f))
    for seed in [2,3]:
        out=SESSION/f'seed_{seed}';dl=DOWNLOAD/f'seed_{seed}';out.mkdir(parents=True,exist_ok=True);dl.mkdir(parents=True,exist_ok=True)
        for part in ['manifests','logs','provenance']:(out/part).mkdir(exist_ok=True)
        entries={k:v for k,v in state['runs'].items() if v['seed']==seed}
        snapshot={k:v for k,v in state.items() if k!='runs'};snapshot['runs']=entries
        dump(out/'training-status.json',snapshot)
        shutil.copy2(DATA/'meta.json',out/'data-meta.json')
        dump(out/'data-sha256.json',{n:v['sha256'] for n,v in inventory.items()})
        for name in ['provenance.json','environment.txt','edit-validation.json','recovery-verification.json','monitor.json','interruption-alert.json','status-before-seed2-LightGCN-resume.json']:
            if (BASE/name).exists():shutil.copy2(BASE/name,out/'provenance'/name)
        for name in ['backbone_entry.py','run_additional_seeds.py','package_results.py','watch_queue.py','seed1-preservation.json']:
            shutil.copy2(BASE/name,out/'provenance'/name)
        for name in [f'intervention-s{seed}.log','queue.log']:
            if (BASE/name).exists():shutil.copy2(BASE/name,out/'logs'/name)
        rows=[];weights=[];edited=[];topks=[];detail=[]
        groups=json.loads((out/'downloads.json').read_text()) if (out/'downloads.json').exists() else []
        for name,e in entries.items():
            model=e['backbone'];run=Path(e['run_dir']);manifest=json.loads((run/'manifest.json').read_text())
            shutil.copy2(run/'manifest.json',out/'manifests'/f'{model}.json')
            log=Path(e['log'])
            if log.exists():shutil.copy2(log,out/'logs'/f'{model}.log')
            for record in ['effective-config.json','progress.json','restoration.json']:
                if (run/record).exists():shutil.copy2(run/record,out/'provenance'/f'{model}-{record}')
            edited.append({'backbone':model,'seed':seed,'state':e['state'],'local_path':str(run/'train_edited.csv'),
                           'sha256':sha(run/'train_edited.csv'),'bytes':(run/'train_edited.csv').stat().st_size,
                           'budget_requested':manifest['budget_requested'],'n_edits_actual':manifest['n_edits_actual'],
                           'n_train_before':manifest['n_train_before'],'n_train_after':manifest['n_train_after']})
            if e['state']!='completed':continue
            with Path(e['test_csv']).open(newline='') as f:
                reader=csv.DictReader(f);assert reader.fieldnames==fields;values=list(reader)
                assert len(values)==1 and values[0]['seed']==str(seed);rows.extend(values)
            best=Path(e['best_checkpoint'])
            sys.path.insert(0,str(ROOT/'code/method_coserec/src'));import _compat
            import torch
            c=torch.load(best,map_location='cpu',weights_only=False)
            assert c['epoch']==manifest['best_epoch'] and c['best_valid_score']==manifest['best_valid_score']
            assert f'restored the best validation epoch ({c["epoch"]}) from {best.name}' in log.read_text()
            weights.append({'backbone':model,'checkpoint':best.name,'bytes':best.stat().st_size,'sha256':sha(best),'local_path':str(best)})
            weight_target=dl/f'{model}_best.pth';clone(best,weight_target)
            if not any(g['group']==f'{model}_best' for g in groups):groups.append(split(f'{model}_best',weight_target))
            topk=run/'topk.csv';assert sha(topk)==e['topk_sha256']
            target=dl/f'{model}_topk.csv';clone(topk,target)
            compressed=dl/f'{model}_topk.csv.gz'
            if not compressed.exists():
                with topk.open('rb') as src,compressed.open('wb') as f:
                    with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as dst:shutil.copyfileobj(src,dst)
            if not any(g['group']==f'{model}_topk_gzip' for g in groups):groups.append(split(f'{model}_topk_gzip',compressed))
            with topk.open('rb') as f:count=sum(1 for _ in f)-1
            assert count==6193800
            topks.append({'backbone':model,'seed':seed,'local_path':str(target),'compressed_local_path':str(compressed),
                          'bytes':topk.stat().st_size,'sha256':e['topk_sha256'],'rows':count,'users':123876,'topk':50})
            detail.append({'backbone':model,'best_epoch':manifest['best_epoch'],'best_valid_ndcg20':manifest['best_valid_score']})
        assert len({x['sha256'] for x in edited})==1,'Backbones must share edited train'
        dump(out/'edited-train-sha256.json',edited);dump(out/'weights.json',weights);dump(out/'downloads.json',groups);dump(out/'topk-files.json',topks)
        with (out/'metrics.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        all_rows.extend(rows)
        lines=[f'# CDS & Vinyl — session_C / seed {seed}','',
               f'정리 시각: {dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat()} (Asia/Seoul).',
               '담당: random_add × BPR, LightGCN. seed 1 결과는 기존 위치에 보존하며 이 폴더는 추가 seed 결과입니다.','',
               '| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 |',
               '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for e in entries.values():
            r=next((r for r in rows if r['backbone']==e['backbone']),{})
            vals=[r.get(k,'—') for k in ['recall@20','ndcg@20','arp@20','aplt@20','tail_recall@20','gini@20','coverage@20']]
            lines.append('| '+' | '.join([e['backbone'],e['state'],*vals])+' |')
        lines.extend(['','## 모델 선택과 시간','',
                      '| 백본 | 최적 epoch (0 기준) | valid NDCG@20 | 실행 구간 시간 |','|---|---:|---:|---|'])
        for e in entries.values():
            d=next((x for x in detail if x['backbone']==e['backbone']),{})
            elapsed='대기'
            if e.get('started_at_utc'):
                end=(e.get('completed_at_utc') or e.get('failed_at_utc') or state['updated_at_utc']) if e['state'] in ('completed','failed','interrupted') else dt.datetime.now(dt.timezone.utc).isoformat()
                elapsed=f"{(dt.datetime.fromisoformat(end)-dt.datetime.fromisoformat(e['started_at_utc'])).total_seconds():.3f}초"
            lines.append(f'| {e["backbone"]} | {d.get("best_epoch","미완료")} | {d.get("best_valid_ndcg20","미완료")} | {elapsed} |')
        lines.extend(['','## 조건과 보관','',
            f'CPU, seed {seed}, 최대 300 epochs, eval_step 5, stopping_step 4, valid NDCG@20 모델 선택, Top-50, 최종 K=10/20/50.',
            '첨부 CoSeRec 공통 run_backbone.py·evaluate.py·백본 YAML을 변경 없이 사용합니다. 별도 래퍼는 복구용 저장/heartbeat만 추가하며 원래 학습 루프와 설정을 유지합니다.',
            'train/eval/export batch 2048/4096/512, embedding_size64, learning_rate0.001; LightGCN n_layers2.',
            f'윤지 원본 intervene.py --method random_add --budget_frac 0.05 --seed {seed}. 요청/적용 65,251건, train 1,305,012 → 1,370,263행.',
            'seed별 편집 train을 한 번 생성해 두 백본이 공유합니다. 원본 valid/test 각123,876행과 item_stats를 그대로 사용합니다.',
            f'편집 train SHA-256: {edited[0]["sha256"]}.',
            'metrics.csv는 완료된 백본의 K10/20/50 전체 지표만 원본 CSV 문자열 정밀도로 저장합니다.',
            'weights.json은 backbone/checkpoint/bytes/sha256/local_path 키의 JSON 배열이며 실제 Top-50 생성에 사용한 최적 .pth만 포함합니다.',
            '가중치·Top-50 CSV/gzip은 DOWNLOADS.md에 링크된 별도 파일입니다. 25MiB 분할본 및 복원 스크립트를 제공합니다.',
            '복구용 recovery/latest.pth와 검증 최적 recovery/best.pth를 구분합니다. Python/NumPy/Torch RNG와 train/valid loader generator 상태를 첫 epoch부터 저장합니다.',
            '최초 기동은 queue.py 이름이 표준 모듈과 충돌해 학습 시작 전에 종료됐으며 run_additional_seeds.py로 변경해 해결했습니다. 초기 오류와 재기동 이력은 로그/attempt_history에 보존합니다.',
            '중단 알림 자동화 재활성화는 예약 작업 10개 한도로 거절됐습니다. 로컬 heartbeat/중단 기록은 유지하지만 외부 사용자 알림은 현재 비활성 상태입니다.',
            '진행/중단/실패는 완료가 아닙니다. 미완료 백본의 테스트 CSV·Top50·완료 manifest·최종 가중치는 아직 없으며 weights.json/metrics.csv에 넣지 않습니다.',
            '현재 작업공간에는 youngmin Git checkout이 없어 로컬 지정 경로에 정리하며 commit/push하지 않습니다.','',
            '## 가중치 보관 위치',''])
        for e in entries.values():lines.append(f'- {e["backbone"]}: {e["best_checkpoint"]} (완료 전에는 중간 가중치).')
        interrupted=[(e,h) for e in entries.values() for h in e.get('attempt_history',[]) if h.get('state')=='interrupted']
        if interrupted:
            lines.extend(['','## 중단·재개 이력',''])
            for e,h in interrupted:
                lines.append(f'- {e["backbone"]}: 마지막 완료 epoch {h.get("last_completed_training_epoch","확인 불가")}에서 중단 확인. 원인: {h.get("reason","확인 불가")}.')
            for e in entries.values():
                restoration=Path(e['run_dir'])/'restoration.json'
                if restoration.exists():
                    r=json.loads(restoration.read_text())
                    lines.append(f'- {e["backbone"]}: epoch {r["source_epoch"]} 체크포인트에서 {r["next_epoch"]}부터 모델·옵티마이저·조기종료·난수 상태를 복원해 재개.')
        (out/'README.md').write_text('\n'.join(lines)+'\n')
        shutil.copy2(SESSION/'restore.py',out/'restore.py')
        (out/'RESTORE.md').write_text('# 분할 파일 복원\n\nDOWNLOADS.md에서 해당 그룹의 조각을 모두 다운로드하세요. Python 표준 라이브러리만 필요합니다.\n\n```bash\npython restore.py --group BPR_best --parts-dir /path/to/parts\npython restore.py --group BPR_topk_gzip --parts-dir /path/to/parts\npython restore.py --group LightGCN_best --parts-dir /path/to/parts\npython restore.py --group LightGCN_topk_gzip --parts-dir /path/to/parts\n```\n\n완료된 그룹만 downloads.json에 들어갑니다. 모든 조각 및 복원 파일의 SHA-256/bytes를 검증합니다. `.csv.gz`는 gzip으로 해제할 수 있습니다.\n')
        index=['# 별도 다운로드','',f'[결과 ZIP]({dl/f"session_C_seed{seed}_results.zip"})','']
        for g in groups:
            index.extend([f'## {g["group"]}','',f'[전체 파일]({g["local_path"]})',''])
            index.extend(f'- [{p["file"]}]({p["local_path"]})' for p in g['parts']);index.append('')
        for t in topks:index.extend(['',f'[{t["backbone"]} Top-50 CSV]({t["local_path"]})'])
        (out/'DOWNLOADS.md').write_text('\n'.join(index)+'\n');shutil.copy2(out/'DOWNLOADS.md',dl/'DOWNLOADS.md')
        dump(out/'file-sha256.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p.name!='file-sha256.json'})
        pkg=dl/f'session_C_seed{seed}_results.zip';tmp=pkg.with_name(pkg.name+'.tmp')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.rglob('*')):
                if p.is_file():z.write(p,str(Path('experiments/amazon_cds_and_vinyl/results/session_C')/f'seed_{seed}'/p.relative_to(out)))
        with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
        tmp.replace(pkg);(dl/(pkg.name+'.sha256')).write_text(sha(pkg)+'  '+pkg.name+'\n')
        print('PACKAGED seed',seed,'completed metrics',len(rows),flush=True)
    with (BASE/'metrics_all_seeds.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(all_rows)
    print('Seed 1 protected files verified unchanged.',flush=True)

if __name__=='__main__':main()
