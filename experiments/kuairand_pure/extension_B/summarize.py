"""Validate and summarize the three BPR training seeds; preserve raw artifacts."""
import argparse,csv,json,statistics,subprocess,sys,time
from pathlib import Path
PURE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PURE))
from common import RUNTIME,ROOT,save_json,sha

def summarize():
    out=PURE/'results/extension_B';out.mkdir(parents=True,exist_ok=True)
    rows=[];weights=[];reference=None
    for seed in [1,2,3]:
        name=f'random_drop-BPR-s{seed}';run=RUNTIME/('runs' if seed==1 else 'extension')/name
        m=json.loads((run/'manifest.json').read_text());c=json.loads((run/'resolved_config.json').read_text())
        assert m['seed']==c['seed']==seed and m['model']=='BPR' and m['method']=='random_drop'
        assert m['state']=='completed' and m['training_completed'] and m['evaluation_completed'] and m['exit_code']==0
        assert all((run/f).exists() and sha(run/f)==v for f,v in m['outputs'].items())
        identity={k:m[k] for k in ['edited_train_sha256','evaluation_input_hashes','mapping_hashes','locked_code_commit','lock_sha256']}
        if reference is None:reference=identity
        assert identity==reference,'different data/code across seeds'
        metrics=json.loads((run/'metrics.json').read_text())
        for source in ['standard_valid','standard_test','random_test']:
            d=metrics[source];assert d['events']==d['positives']+d['negatives']
            assert 0<=d['user_weighted_auc']<=1
        rows.append({'seed':seed,'best_epoch':m['best_epoch'],'epochs_trained':m['epochs_trained'],'elapsed_seconds':m['elapsed_seconds'],**{s+'_gauc':metrics[s]['user_weighted_auc'] for s in ['standard_valid','standard_test','random_test']}})
        weights.append({'seed':seed,'model':'BPR','method':'random_drop','local_path':str(run/'best.pth'),'bytes':(run/'best.pth').stat().st_size,'sha256':sha(run/'best.pth'),'external_upload_status':'not_uploaded'})
    with (out/'summary-seeds.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report={'dataset':'KuaiRand-Pure','method':'random_drop','model':'BPR','training_seeds':[1,2,3],'edit_seed':1,'completed':3,'checks':'all manifests and raw output hashes verified; same edited training and evaluation inputs','verification_scope':'shared code/packages/all data and B random_drop input; unrelated CoSeRec excluded by user decision','shared_identity':reference,'rows':rows,'statistics':{s:{'mean':statistics.mean(r[s+'_gauc'] for r in rows),'sample_std':statistics.stdev(r[s+'_gauc'] for r in rows),'n':3} for s in ['standard_valid','standard_test','random_test']}}
    save_json(out/'completion-check.json',report);save_json(out/'weights.json',weights)
    text='# B · Pure random_drop BPR · 3-seed 결과\n\n학습·최적 체크포인트 복원·일반/무작위 노출 점수 생성·평가를 seed 1·2·3 모두 완료했다. 모델 학습 RNG만 다르고 편집 seed=1 입력은 고정이다. LightGCN·SASRec·Baby는 이 큐에서 실행하지 않았다.\n\n| 학습 seed | 최적 epoch | 검증 GAUC | 일반 테스트 GAUC | 무작위 테스트 GAUC |\n|---|---:|---:|---:|---:|\n'
    for r in rows:text+=f"| {r['seed']} | {r['best_epoch']} | {r['standard_valid_gauc']:.6f} | {r['standard_test_gauc']:.6f} | {r['random_test_gauc']:.6f} |\n"
    text+='\n[정밀 수치](summary-seeds.csv), [완료·해시 점검](completion-check.json), [가중치 보관 상태](weights.json). seed 1 상세는 [session_B](../session_B/), seed 2·3 상세는 이 디렉터리에 있다.\n\n'
    for source,v in report['statistics'].items():text+=f"- {source} GAUC: 평균 {v['mean']:.6f}, 표본 표준편차 {v['sample_std']:.6f}, n=3.\n"
    text+='\n같은 데이터에서 학습 RNG만 바꾼 반복이므로 편집 표본 변화·도메인 일반화의 불확실성까지 포함한 결과는 아니다. 원래 공통 L 검증과 같게 모델·학습·평가 코드를 사용했다. 사용자 지시에 따라 B가 쓰지 않는 CoSeRec 편집의 재현 불일치는 실행을 막는 조건에서 제외하고, B의 실제 전체 데이터·split·mapping·random_drop 입력과 공통 코드·패키지는 엄격히 대조했다. 각 manifest의 verification_scope와 ignored_unrelated_edit_mismatches를 참조한다.\n\n가중치·원본 노출 점수·top50은 로컬 runtime에 보존하며 이 결과 커밋에서 외부 업로드 완료를 주장하지 않는다.\n'
    (out/'README.md').write_text(text)
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--wait-for-batch',action='store_true');p.add_argument('--publish',action='store_true');a=p.parse_args()
    if a.wait_for_batch:
        path=ROOT/'runs/kuairand_pure/session_B_batch/status.json'
        while True:
            d=json.loads(path.read_text())
            if d['state']=='completed' and d.get('publication') in ['pushed','needs_attention']:break
            if d['state']=='blocked_or_failed':raise SystemExit('batch failed; summary not marked complete')
            time.sleep(10)
    report=summarize();print(json.dumps(report['statistics'],indent=2),flush=True)
    if a.publish:
        paths=['experiments/kuairand_pure/results/session_B','experiments/kuairand_pure/results/extension_B']
        subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True)
        if subprocess.run(['git','diff','--cached','--quiet'],cwd=ROOT).returncode:
            subprocess.run(['git','commit','-m','Summarize completed Pure random_drop BPR seeds 1-3'],cwd=ROOT,check=True)
        for _ in range(3):
            if subprocess.run(['git','push','origin','youngmin'],cwd=ROOT).returncode==0:return
            if subprocess.run(['git','diff','--quiet'],cwd=ROOT).returncode:break
            subprocess.run(['git','fetch','origin','youngmin'],cwd=ROOT,check=True)
            subprocess.run(['git','merge','--no-edit','origin/youngmin'],cwd=ROOT,check=True)
        raise SystemExit('summary prepared; push needs attention')
if __name__=='__main__':main()
