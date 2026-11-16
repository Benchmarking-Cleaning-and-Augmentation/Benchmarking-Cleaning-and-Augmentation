"""Session A postprocessing only: validate the two assigned runs and publish small results.

Does not train models, change the reviewed pipeline/config/lock, or upload weights.
May wait in the background while run_experiments.py completes its sequential queue.
"""
import argparse, fcntl, json, os, re, subprocess, sys, tarfile, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from common import HERE, ROOT, RUNTIME, csv, read, save_json, sha
from protocol_lock import verify
import pandas as pd
RESULT=HERE/'results/session_A'
MODELS=('BPR','LightGCN')

def check(model,lock):
    name=f'baseline-{model}-s1'; run=RUNTIME/'runs'/name
    m=json.loads((run/'manifest.json').read_text())
    if m.get('state')!='completed' or m.get('smoke') or m.get('exit_code')!=0: raise ValueError(name+' is not a successful final run')
    if not m.get('training_completed') or not m.get('evaluation_completed'): raise ValueError('incomplete phases')
    if m['lock_sha256']!=sha(HERE/'protocol-lock.json') or m['locked_code_commit']!=lock['code_commit']: raise ValueError('lock mismatch')
    if m['inputs_signature']!=lock['inputs_signature']: raise ValueError('input signature')
    if m['edited_train_sha256']!=lock['inputs']['edits']['baseline/train_edited.csv']: raise ValueError('edited train')
    if m['config_sha256']!=lock['code']['experiments/kuairand_pure/config.json']: raise ValueError('config')
    if not 0<m['best_epoch']<=m['epochs_trained']<=300 or m['best_epoch']%5: raise ValueError('epochs')
    for filename,expected in m['outputs'].items():
        if sha(run/filename)!=expected: raise ValueError('changed output '+filename)
    metrics=json.loads((run/'metrics.json').read_text())
    for source in ['standard_valid','standard_test','random_test']:
        actual=metrics[source]; expected=lock['data_summary']['splits'][source]['warm']
        for key in ['events','users','positives','negatives']:
            if actual[key]!=expected[key]: raise ValueError('support '+source+' '+key)
        if m['evaluation_input_hashes'][source]!=lock['inputs']['data'][source+'.csv']: raise ValueError('evaluation input')
        for key in ['user_weighted_auc','macro_user_auc','pooled_auc']:
            if actual[key] is None or not 0<=actual[key]<=1: raise ValueError('AUC range')
    for key,actual in metrics['full_vocabulary'].items():
        if actual['users']!=lock['data_summary']['eligible']['users'] or actual['items']!=lock['data_summary']['eligible']['items']: raise ValueError('vocabulary/population')
        if actual['slots']!=actual['users']*actual['effective_k']: raise ValueError('exposure denominator')
        for metric in ['Gini','Coverage','APLT']:
            if not 0<=actual[metric]<=1: raise ValueError('popularity metric range')
    public=RESULT/(name+'.manifest.json')
    if json.loads(public.read_text())!=m: raise ValueError('public manifest mismatch')
    for filename in ['metrics.json','metrics.csv','epochs.csv','resolved_config.json']:
        if sha(RESULT/(name+'.'+filename))!=sha(run/filename): raise ValueError('public artifact mismatch')
    return m,metrics

def publish():
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if branch!='youngmin': raise ValueError('publication restricted to youngmin')
    paths=['experiments/kuairand_pure/SESSION_A_STATUS.json','experiments/kuairand_pure/results/session_A']
    subprocess.run(['git','add','--',*paths],cwd=ROOT,check=True)
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=ROOT).returncode:
        staged=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT,text=True).splitlines()
        if any(not (p==paths[0] or p.startswith(paths[1]+'/')) for p in staged): raise ValueError('unrelated staged changes; not committing')
        subprocess.run(['git','commit','-m','Record completed Pure session A baseline BPR and LightGCN results'],cwd=ROOT,check=True)
    for attempt in range(5):
        if subprocess.run(['git','push','origin','HEAD:youngmin'],cwd=ROOT).returncode==0: return
        remote=subprocess.check_output(['git','ls-remote','--heads','origin','youngmin'],cwd=ROOT,text=True).split()[0]
        if not re.fullmatch('[0-9a-f]{40}',remote): raise ValueError('invalid remote ref')
        subprocess.run(['git','fetch','origin',remote],cwd=ROOT,check=True)
        subprocess.run(['git','merge','--no-edit',remote],cwd=ROOT,check=True)
        verify(HERE/'protocol-lock.json')
    raise RuntimeError('result push did not succeed after five attempts')

def finalize(lock):
    reports={model:check(model,lock) for model in MODELS}
    packages=RUNTIME/'artifacts'; packages.mkdir(exist_ok=True)
    weights={}; rows=[]; frames=[]
    for model,(m,metrics) in reports.items():
        name=f'baseline-{model}-s1'; run=RUNTIME/'runs'/name
        archive=packages/f'kuairand-pure-{name}.tar.gz'
        if not archive.exists():
            tmp=archive.with_suffix('.partial')
            with tarfile.open(tmp,'w:gz') as t:
                for filename in ['best.pth','manifest.json','resolved_config.json']:
                    t.add(run/filename,arcname=name+'/'+filename)
            tmp.replace(archive)
        weights[model]={'status':'not_uploaded','checkpoint_sha256':m['checkpoint_sha256'],
            'checkpoint_bytes':(run/'best.pth').stat().st_size,'archive_sha256':sha(archive),
            'archive_bytes':archive.stat().st_size,'local_archive':str(archive),
            'note':'local retention only; this path is not a shared download URL'}
        rows.append({'model':model,'epochs_trained':m['epochs_trained'],'best_epoch':m['best_epoch'],
            'valid_GAUC':m['best_valid_gauc'],'standard_test_GAUC':metrics['standard_test']['user_weighted_auc'],
            'random_test_GAUC':metrics['random_test']['user_weighted_auc'],
            'standard_test_pooled_AUC':metrics['standard_test']['pooled_auc'],
            'random_test_pooled_AUC':metrics['random_test']['pooled_auc'],
            'elapsed_seconds':m['elapsed_seconds'],'peak_rss_gib':m['peak_rss_kib']/1024**2,
            'APLT@20':metrics['full_vocabulary']['20']['APLT'],'Coverage@20':metrics['full_vocabulary']['20']['Coverage']})
        frames.append(read(run/'metrics.csv'))
    csv(pd.DataFrame(rows),RESULT/'summary.csv'); csv(pd.concat(frames,ignore_index=True),RESULT/'metrics.csv')
    save_json(RESULT/'weights.json',weights)
    save_json(RESULT/'completion-check.json',{'passed':True,'completed_final_runs':2,'smoke_included':False,
        'locked_code_commit':lock['code_commit'],'lock_sha256':sha(HERE/'protocol-lock.json'),
        'inputs_signature':lock['inputs_signature'],'checks':['all output hashes','checkpoint retention','public artifact equality','fixed exposure supports','fixed vocabulary denominator','metric ranges','epochs and final flags']})
    state=json.loads((RESULT/'status.json').read_text()); state.update(state='completed',training_completed=True,evaluation_completed=True,protocol_lock_ready=True,independent_L_review='passed_verified')
    save_json(RESULT/'status.json',state)
    p=HERE/'SESSION_A_STATUS.json'; state=json.loads(p.read_text());state.update(execution_state='completed',training_completed=True,evaluation_completed=True,completed_final_runs=2,final_runs={f'baseline-{m}-s1':'completed' for m in MODELS},weights='locally archived; not_uploaded')
    save_json(p,state)
    lines=['# Pure 세션 A · 최종 학습·평가 2/2 완료','',
        'baseline × BPR, LightGCN, seed 1 두 run만 순차 실행했다. L 검증 후 ready=true lock을 발행했고, 동일 코드·설정·데이터·편집 입력을 유지했다. 기존 Baby Products 실행기와 결과는 보존했다.','',
        '| 모델 | 학습 epoch | 최적 epoch | 검증 GAUC | 일반 테스트 GAUC | 무작위 테스트 GAUC | 총 시간 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['model']} | {r['epochs_trained']} | {r['best_epoch']} | {r['valid_GAUC']:.6f} | {r['standard_test_GAUC']:.6f} | {r['random_test_GAUC']:.6f} | {r['elapsed_seconds']/60:.1f}분 |")
    lines.extend(['','최적 체크포인트를 복원한 뒤 원본 이벤트별 점수 export, 일반·무작위 노출 평가, 전체 vocabulary top50 생성·평가를 완료했다. 일반 테스트는 270,957건, 무작위 테스트는 1,001,763건이며, 두 모델에서 같은 event hash와 지원 수를 확인했다. GAUC는 두 라벨이 모두 있는 사용자의 AUC를 이벤트 수로 가중한다. 두 평가 소스의 양성률·UI·아이템 분포가 다르므로 숫자 차이만으로 인과 효과를 주장하지 않는다.','',
        '[전체 지표](metrics.csv) · [요약](summary.csv) · [완료 검증](completion-check.json) · [상태](status.json) · [가중치 보관](weights.json) · [L 검증](../../reviews/session_L.json) · [고정 lock](../../protocol-lock.json)','',
        '원본 가중치·점수·top50은 runtime에 보존했다. 모델별 체크포인트 패키지는 로컬 보관이며 업로드 상태는 not_uploaded다. Git에는 작은 지표·manifest·로그·환경·보관 SHA만 올렸다. [smoke](../smoke_A/README.md)는 최종 결과에 포함하지 않았다. 단일 seed 결과다.'])
    (RESULT/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'completed':2,'rows':rows,'weights':weights},indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--wait',action='store_true');p.add_argument('--publish',action='store_true');p.add_argument('--check-model',choices=MODELS);a=p.parse_args()
    lock=verify(HERE/'protocol-lock.json')
    if a.check_model:
        m,metrics=check(a.check_model,lock); print(a.check_model,'validated completed final run',m['best_epoch']);return
    with (RUNTIME/'.session-A-finalizer.lock').open('w') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while a.wait:
            status=json.loads((RESULT/'status.json').read_text())
            if status.get('state')=='completed': break
            if any(v.get('state')=='failed' for v in status.get('runs',{}).values()):
                raise RuntimeError('queue failed; inspect preserved run manifests and logs')
            pid=int((RUNTIME/'.machine-queue.lock').read_text())
            try: os.kill(pid,0)
            except ProcessLookupError: raise RuntimeError('queue process ended before completion')
            with (RUNTIME/'.machine-queue.lock').open('r') as machine_lock:
                try: fcntl.flock(machine_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError: pass
                else:
                    latest=json.loads((RESULT/'status.json').read_text())
                    if latest.get('state')=='completed': break
                    raise RuntimeError('queue released its lock before completion')
            time.sleep(10)
        finalize(verify(HERE/'protocol-lock.json'))
        if a.publish: publish()

if __name__=='__main__': main()
