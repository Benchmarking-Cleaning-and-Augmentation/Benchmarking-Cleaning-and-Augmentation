"""Collect completed Baby Products coserec (insert-only) seed 2 runs into this folder. Re-run as runs finish.

    python experiments/baby_products/results/session_F_extra_seeds/collect.py
Reads runs/baby_products (not committed) and writes metrics.csv, manifests/, logs/, training-status.json, README.md.
"""
import csv, json, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = ROOT / 'runs/baby_products'
SEEDS, MODELS = (2,), ('BPR', 'LightGCN')  # seed 3 is run by other sessions (results/session_F_seed3_*)


def main():
    status = json.loads((BASE / 'training-status.json').read_text())
    (HERE / 'manifests').mkdir(exist_ok=True)
    (HERE / 'logs').mkdir(exist_ok=True)
    rows, kept, pending = [], {}, []
    for s in SEEDS:
        for f, dst in [(BASE / f'interventions/coserec-s{s}/manifest.json', f'coserec-s{s}.edit-manifest.json'),
                       (BASE / f'interventions/coserec-s{s}/provenance.json', f'coserec-s{s}.provenance.json')]:
            if f.exists():
                shutil.copyfile(f, HERE / 'manifests' / dst)
        if (BASE / f'logs/intervene-coserec-s{s}.log').exists():
            shutil.copyfile(BASE / f'logs/intervene-coserec-s{s}.log', HERE / 'logs' / f'intervene-coserec-s{s}.log')
        for m in MODELS:
            name = f'coserec-5pct-{m}-s{s}'
            entry = status['runs'].get(name)
            res = BASE / 'results' / (name + '.csv')
            if not (entry and entry.get('state') == 'completed' and res.exists() and (BASE / 'runs' / name / 'topk.csv').exists()):
                pending.append(name)
                continue
            rows += list(csv.DictReader(res.open()))
            kept[name] = {k: entry.get(k) for k in ['state', 'exit_code', 'started', 'finished']}
            shutil.copyfile(BASE / 'runs' / name / 'manifest.json', HERE / 'manifests' / (name + '.json'))
            shutil.copyfile(BASE / 'logs' / (name + '.log'), HERE / 'logs' / (name + '.log'))
    if rows:
        with (HERE / 'metrics.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    (HERE / 'training-status.json').write_text(json.dumps({'completed': kept, 'not_completed': pending}, indent=2) + '\n')
    lines = ['# Session F 추가 seed · Baby Products coserec(insert-only) seed 2', '',
             '`../session_F/`의 seed 1에 이어 같은 설정으로 seed 2를 더 돌린 결과입니다(seed 3은 다른 세션이 `../session_F_seed3_*/`에서 진행). 가중치와 top-50 CSV는 올리지 않았습니다.', '',
             '## 테스트 지표 @20 (seed 1은 `../session_F/metrics.csv`)', '',
             '| 백본 | seed | 최적 epoch | valid NDCG@20 | Recall | NDCG | ARP | Gini | Coverage |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in sorted(rows, key=lambda r: (r['backbone'], int(r['seed']))):
        lines.append(f"| {r['backbone']} | {r['seed']} | {r['best_epoch']} | {float(r['best_valid_score']):.4f} | {float(r['recall@20']):.5f} | "
                     f"{float(r['ndcg@20']):.5f} | {float(r['arp@20']):.1f} | {float(r['gini@20']):.4f} | {float(r['coverage@20']):.4f} |")
    lines += ['', f'- 완료: {", ".join(kept) or "없음"}', f'- 미완료: {", ".join(pending) or "없음"}', '',
              '## 해석상 주의', '',
              '- seed를 바꾸면 coserec이 뽑는 삽입 샘플(편집)과 모델 초기화·negative sampling이 함께 바뀝니다. 변동의 원인을 하나로 가를 수 없고 seed 2만으로 유의성을 주장하지 않습니다.',
              '- 편집은 insert-only(`--sub_frac 0`)이고 train은 986,505건입니다. 편집 manifest는 [manifests/](manifests/)에 있습니다.',
              '- 이 머신의 컨테이너가 하루에 한 번쯤 재시작되어 진행 중이던 run이 중단되고 처음부터 다시 돌았습니다. 완료한 run의 결과만 위에 들어 있습니다.',
              '- 전체 지표(반올림 없음)는 [metrics.csv](metrics.csv)에 있습니다.']
    (HERE / 'README.md').write_text('\n'.join(lines) + '\n')
    print('collected', list(kept), 'pending', pending)


if __name__ == '__main__':
    main()
