"""Validate finished repeats, retain checkpoints locally, and summarize seeds 1/2/3."""
import json,re,tarfile,shutil
from pathlib import Path
import pandas as pd
from repeat_common import *

def validate_completed(job):
    run=RUNTIME/job['dataset']/name(job);pub=PUBLIC/job['dataset']/name(job)
    m=json.loads((run/'manifest.json').read_text())
    if m.get('state')!='completed' or m.get('exit_code')!=0 or not m.get('evaluation_completed') or int(m['seed'])!=job['seed']:raise ValueError('incomplete/mislabeled repeat')
    if m['extension_lock_sha256']!=sha(LOCK):raise ValueError('repeat lock mismatch')
    if job['dataset']=='kuairand_pure':
        if m['smoke']:raise ValueError('smoke in final data')
        config=json.loads((run/'resolved_config.json').read_text())
        expected=json.loads(LOCK.read_text())['pure_resolved_configs'][f"{job['model']}-s{job['seed']}"]
        if config!=expected:raise ValueError('actual resolved config mismatch')
        for f,h in m['outputs'].items():
            if sha(run/f)!=h:raise ValueError('changed Pure output '+f)
        metrics=json.loads((run/'metrics.json').read_text());base=json.loads((PURE/'protocol-lock.json').read_text())
        for source in ['standard_valid','standard_test','random_test']:
            for field in ['events','users','positives','negatives']:
                if metrics[source][field]!=base['data_summary']['splits'][source]['warm'][field]:raise ValueError('Pure denominator changed')
        checkpoint=run/'best.pth'
    else:
        if int(m['backbone_seed'])!=job['seed']:raise ValueError('actual Baby seed mismatch')
        for f,h in m['outputs'].items():
            if sha(Path(m['checkpoint_path']) if f=='checkpoint' else run/f)!=h:raise ValueError('changed Baby output '+f)
        checkpoint=Path(m['checkpoint_path'])
    if sha(checkpoint)!=m['checkpoint_sha256']:raise ValueError('checkpoint changed')
    if sha(run/'metrics.csv')!=sha(pub/'metrics.csv'):raise ValueError('public metric export differs')
    return m,checkpoint

def baby_long(frame):
    rows=[]
    for _,r in frame.iterrows():
        for col in frame:
            match=re.fullmatch(r'(recall|ndcg|arp|aplt|tail_recall|gini|coverage)@(10|20|50)',col)
            if not match:continue
            metric,k=match.groups();support=r.get('tail_recall_support@'+k) if metric=='tail_recall' else r.get('n_users_with_truth')
            rows.append({'dataset':'baby_products','model':r['backbone'],'seed':int(r['seed']),
                'eval_source':'full_vocabulary_test','metric':metric,'K':int(k),'value':float(r[col]),'support':support})
    return pd.DataFrame(rows)

def pure_long(frame):
    out=frame[['model','seed','eval_source','metric','K','value','support']].copy();out['dataset']='kuairand_pure';return out

def update_summary():
    PUBLIC.mkdir(parents=True,exist_ok=True)
    frames=[];weights={};completed=[]
    for model in MODELS:
        frames.append(pure_long(pd.read_csv(PURE/'results/session_A'/f'baseline-{model}-s1.metrics.csv')))
    baseline=pd.read_csv(ROOT/'experiments/baby_products/analysis/audited_metrics.csv')
    frames.append(baby_long(baseline[(baseline.method=='baseline')&baseline.backbone.isin(MODELS)&(baseline.seed==1)]))
    status=json.loads((PUBLIC/'status.json').read_text())
    for job in jobs():
        key=job['dataset']+'/'+name(job)
        if status['runs'].get(key,{}).get('state')!='completed':continue
        m,checkpoint=validate_completed(job);run=RUNTIME/job['dataset']/name(job)
        frames.append(pure_long(pd.read_csv(run/'metrics.csv')) if job['dataset']=='kuairand_pure' else baby_long(pd.read_csv(run/'metrics.csv')))
        package=RUNTIME/'artifacts'/(job['dataset']+'-'+name(job)+'.tar.gz');package.parent.mkdir(parents=True,exist_ok=True)
        if not package.exists():
            temporary=package.with_suffix('.partial')
            with tarfile.open(temporary,'w:gz') as t:
                t.add(checkpoint,arcname=name(job)+'/best.pth');t.add(run/'manifest.json',arcname=name(job)+'/manifest.json')
                if (run/'resolved_config.json').exists():t.add(run/'resolved_config.json',arcname=name(job)+'/resolved_config.json')
            temporary.replace(package)
        weights[key]={'status':'not_uploaded','checkpoint_sha256':sha(checkpoint),'archive_sha256':sha(package),
            'archive_bytes':package.stat().st_size,'local_archive':str(package),'note':'local path is not a shared download link'}
        completed.append(dict(job,best_epoch=m['best_epoch'],elapsed_seconds=status['runs'][key]['elapsed_seconds']))
        canonical=ROOT/f"experiments/{job['dataset']}/results/extension_A_seed{job['seed']}"
        canonical.mkdir(parents=True,exist_ok=True)
        public=PUBLIC/job['dataset']/name(job)
        for file in public.iterdir():
            if file.is_file():
                suffix='log.txt' if file.name=='run.log.txt' else file.name
                shutil.copyfile(file,canonical/(name(job)+'.'+suffix))
        state_path=canonical/'status.json'
        cstate=json.loads(state_path.read_text()) if state_path.exists() else {'session':'A','seed':job['seed'],'seed_extension':True,'runs':{}}
        cstate['runs'][name(job)]=m
        cstate['completed_runs']=len(cstate['runs']);cstate['planned_runs']=2
        cstate['state']='completed' if cstate['completed_runs']==2 else 'running'
        save_json(state_path,cstate)
    values=pd.concat(frames,ignore_index=True)
    keys=['dataset','model','eval_source','metric','K']
    if values.duplicated([*keys,'seed']).any():raise ValueError('duplicate seed result')
    summary=values.groupby(keys,dropna=False).value.agg(n='count',mean='mean',std='std').reset_index()
    values.to_csv(PUBLIC/'per_seed_metrics.csv',index=False);summary.to_csv(PUBLIC/'mean_std.csv',index=False)
    save_json(PUBLIC/'weights.json',weights);save_json(PUBLIC/'completed_runs.json',completed)
    stage='completed' if len(completed)==8 else ('Baby Products' if sum(j['dataset']=='kuairand_pure' for j in completed)==4 else 'KuaiRand-Pure')
    lines=['# A seed 반복 실행','',f'추가 최종 실행 **{len(completed)}/8개 완료**, 현재 단계: **{stage}**. 기존 seed 1 네 결과를 재사용하고 seed 2·3만 추가한다. KuaiRand 4회가 모두 끝난 후 Baby Products 4회를 시작한다.','',
        '[상태](status.json) · [seed별 지표](per_seed_metrics.csv) · [평균·표본 표준편차](mean_std.csv) · [가중치 보관 SHA](weights.json)','',
        'n은 실제로 모인 seed 수다. n=1/2인 행을 3-seed 완료로 표현하지 않는다. 평균/표준편차는 dataset·백본·평가 소스·metric·K가 같은 행끼리만 계산한다. raw 점수·top50·체크포인트는 runtime에 보관하며 가중치 업로드 상태는 not_uploaded다.']
    (PUBLIC/'README.md').write_text('\n'.join(lines)+'\n')
