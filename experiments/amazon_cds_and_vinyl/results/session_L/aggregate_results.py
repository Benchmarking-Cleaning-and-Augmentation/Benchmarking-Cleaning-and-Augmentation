"""Aggregate final SASRec test metrics only after seeds 1,2,3 all succeed."""
import argparse,csv,json,math,statistics
from pathlib import Path
METRICS=['recall','ndcg','arp','aplt','tail_recall','tail_recall_support','gini','coverage']
KEYS=['n_users_ranked','n_users_with_truth']+[f'{name}@{k}' for k in [10,20,50] for name in METRICS]
def summarize(values):
    if len(values)!=3 or not all(math.isfinite(float(x)) for x in values):raise ValueError('Exactly three finite seed results required')
    return statistics.mean(values),statistics.stdev(values) # sample n-1 denominator

def aggregate(root):
    rows=[];original_header=None;data_hashes=None
    for seed in [1,2,3]:
        d=root/f'seed_{seed}';status=json.loads((d/'training-status.json').read_text());m=json.loads((d/'manifests/SASRec.json').read_text());weights=json.loads((d/'weights.json').read_text())
        assert status['state']=='completed' and status['final_test_completed'] and status['topk_export_completed'],f'seed {seed} not completed'
        assert m['seed']==m['backbone_seed']==seed and m['method']=='baseline' and m['backbone']=='SASRec'
        for key,val in {'epochs_configured':300,'eval_step':5,'stopping_step':4,'topk_exported':50,'max_item_list_length':50,'n_edits_actual':0,'budget_requested':65251}.items():assert m[key]==val,(seed,key)
        assert status['device']=='cpu' and status['train_batch_size']==2048 and status['eval_batch_size']==4096
        assert len(weights)==1 and weights[0]['backbone']=='SASRec' and weights[0].get('download_url')
        export=json.loads((d/'provenance/topk-export.json').read_text());assert export['rows']==6193800 and export['users']==123876 and export['checkpoint_used']['sha256']==weights[0]['sha256']
        hashes={name:v['sha256'] for name,v in json.loads((d/'data-sha256.json').read_text()).items()}
        if data_hashes is None:data_hashes=hashes
        assert hashes==data_hashes,'Different source data splits or popularity'
        edited=json.loads((d/'edited-train-sha256.json').read_text());assert edited['SASRec']['sha256']==hashes['train.csv']
        with (d/'metrics.csv').open(newline='') as f:
            reader=csv.DictReader(f);header=reader.fieldnames;items=list(reader)
        if original_header is None:original_header=header
        assert header==original_header and len(items)==1 and items[0]['seed']==str(seed) and items[0]['backbone']=='SASRec'
        row=items[0];assert set(KEYS)<=set(row);assert row['best_epoch']==str(m['best_epoch'])
        assert all(math.isfinite(float(row[key])) for key in KEYS)
        rows.append(row)
    assert sorted(int(r['seed']) for r in rows)==[1,2,3]
    summary={'method':'baseline','backbone':'SASRec','n_seeds':3,'ddof':1}
    for key in KEYS:
        mean,std=summarize([float(r[key]) for r in rows]);summary[key+'_mean']=mean;summary[key+'_std']=std
    with (root/'metrics_by_seed.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=original_header);writer.writeheader();writer.writerows(rows) # Original numeric strings preserved.
    with (root/'metrics_summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary));writer.writeheader();writer.writerow(summary)
    metrics20=['recall','ndcg','arp','aplt','tail_recall','gini','coverage']
    lines=['# CDS & Vinyl — session L','', 'baseline × SASRec, seeds 1·2·3 모두 학습 및 최종 K=10·20·50 테스트 평가 완료.','', '## 최종 테스트 K=20: 평균 ± 표본 표준편차','', '| Backbone | Seeds | '+' | '.join(n+'@20' for n in metrics20)+' |','|---|---:|'+'---:|'*len(metrics20)]
    lines.append('| SASRec | 3 | '+' | '.join(f"{summary[n+'@20_mean']:.8f} ± {summary[n+'@20_std']:.8f}" for n in metrics20)+' |')
    lines+=['', '`metrics_by_seed.csv`는 각 seed의 최종 테스트 값을 원래 정밀도의 숫자 문자열로 보관합니다. `metrics_summary.csv`는 K=10·20·50 전체 지표 및 support/user 수의 평균·표본 표준편차, n_seeds=3, ddof=1을 기록합니다. CSV 요약은 반올림 형식을 강제하지 않습니다.','', '| Seed | Best epoch (0-based) | Valid NDCG@20 | Test NDCG@20 | Details |','|---|---:|---:|---:|---|']
    for r in rows:lines.append(f"| {r['seed']} | {r['best_epoch']} | {r['best_valid_score']} | {r['ndcg@20']} | [seed_{r['seed']}](seed_{r['seed']}/README.md) |")
    lines+=['','원본 고정 분할·인기도·편집 SHA, 공통 CoSeRec 고정 코드/YAML, CPU 및 seed 이외 설정 일치를 확인했습니다. baseline 요청 예산은 65,251건, 실제 편집은 모든 seed에서 0건입니다. 각 seed의 실제 최적 가중치와 Top50 압축본은 개별 README/weights.json의 Release 링크로 보존합니다.','', 'seed 1은 네 번 재개했으며 최초 복구 체크포인트에 RNG 상태가 없었던 한계가 있습니다. seed 2·3은 처음부터 매 epoch 전체 복구 상태를 저장합니다. 개별 seed의 로그와 재개 이력은 유지합니다.']
    (root/'README.md').write_text('\n'.join(lines)+'\n');return summary
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:
        assert summarize([1.,2.,3.])==(2.,1.)
        try:summarize([1.,2.])
        except ValueError:pass
        else:raise AssertionError('Partial aggregate was accepted')
        print('Aggregation self-test passed: mean=2, sample std=1, partial seeds rejected')
    else:print(json.dumps(aggregate(a.root),indent=2))
