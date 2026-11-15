"""Audit committed Baby Products results; original session files remain unchanged."""
import hashlib, json, math, re, subprocess
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
RESULTS=ROOT/'experiments/baby_products/results'
OUT=Path(__file__).resolve().parent
ALIASES={'coserec_insert':'coserec','uniform_augmentation':'random_add'}
METHODS=['baseline','random_drop','random_add','repeat_add','uniform_prune','coserec']
MODELS=['BPR','LightGCN','SASRec']

def main():
    common_hashes=None; edited={}; rows=[]; checks=[]; meta=None
    for session in sorted(RESULTS.glob('session_*')):
        csv=session/'metrics.csv'
        if not csv.exists(): continue
        hashes=json.loads((session/'data-sha256.json').read_text())
        required={k:hashes[k] for k in ['train.csv','valid.csv','test.csv','item_stats.csv']}
        if common_hashes is None:common_hashes=required
        assert required==common_hashes,(session,'data mismatch')
        if (session/'data-meta.json').exists():
            d=json.loads((session/'data-meta.json').read_text())
            d={k:v for k,v in d.items() if not k.startswith('source_')}
            if meta is None:meta=d
            assert meta==d,(session,'semantic metadata mismatch')
        if (session/'edited-train-sha256.json').exists():
            d=json.loads((session/'edited-train-sha256.json').read_text())
            h=[v for v in d.values() if isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v)]
            assert len(h)==1,(session,'ambiguous edited hash')
            edit=h[0]
        else: edit=hashes['train.csv'] if session.name=='session_A' else None
        status=json.loads((session/'training-status.json').read_text())
        for row in pd.read_csv(csv).to_dict('records'):
            name=row['run_name']; m=json.loads((session/'manifests'/(name+'.json')).read_text())
            canonical=ALIASES.get(row['method'],row['method'])
            assert status['runs'][name]['state']=='completed' and status['runs'][name]['exit_code']==0
            for field in ['method','backbone','seed','n_edits_actual','n_train_before','n_train_after','budget_requested','epochs_configured','best_epoch','best_valid_score']:
                assert row[field]==m[field],(session,name,field)
            expected={'seed':1,'backbone_seed':1,'epochs_configured':300,'eval_step':5,'stopping_step':4,'embedding_size':64,'learning_rate':0.001,'topk_exported':50,'n_train_before':939529,'budget_requested':46976}
            for k,v in expected.items():assert m[k]==v,(session,name,k)
            actual=0 if canonical=='baseline' else 46976
            sign=0 if canonical=='baseline' else (-1 if canonical in ['random_drop','uniform_prune'] else 1)
            assert m['n_edits_actual']==actual and m['n_train_after']==939529+sign*actual
            assert m['direction']==('none' if sign==0 else 'remove' if sign<0 else 'add')
            if canonical=='coserec':
                assert m['operator']=='insert' and m['sub_frac']==0 and m['top_n']==20 and m['user_weighting']=='history_length'
            if m['backbone']=='SASRec':assert m['max_item_list_length']==50
            assert row['n_users_ranked']==row['n_users_with_truth']==150777
            for k in [10,20,50]:
                assert row[f'tail_recall_support@{k}']==44924
                for metric in ['recall','ndcg','arp','aplt','gini','coverage','tail_recall']:
                    value=row[f'{metric}@{k}'];assert math.isfinite(value) and value>=0
                    if metric!='arp':assert value<=1
                assert row[f'ndcg@{k}']<=row[f'recall@{k}']+1e-12
                count=row[f'coverage@{k}']*36013
                assert abs(count-round(count))<1e-6
            for metric in ['recall','coverage','tail_recall']:
                assert row[f'{metric}@10']<=row[f'{metric}@20']<=row[f'{metric}@50']
            log=session/'logs'/(name+'.log');assert log.exists(),log
            text=log.read_text()
            restored=re.findall(r'restored the best validation epoch \((\d+)\)',text)
            score=re.findall(r'best validation NDCG@20: ([\d.]+)',text)
            assert restored and int(restored[-1])==m['best_epoch'],(name,'restored checkpoint')
            assert score and abs(float(score[-1])-m['best_valid_score'])<1e-8
            assert 'appended to ' in text and name in text
            assert all(int(x)==2048 for x in re.findall(r'train_batch_size = \[(\d+)\]',text))
            assert all(int(x)==4096 for x in re.findall(r'eval_batch_size = \[(\d+)\]',text))
            if canonical in edited:assert edited[canonical]==edit,(canonical,'edited input differs across backbones')
            edited[canonical]=edit
            row.update(source_session=session.name,raw_method=row['method'],method=canonical,edited_train_sha256=edit)
            rows.append(row)
            checks.append({'run':name,'session':session.name,'checks':'passed','log':str(log.relative_to(ROOT))})
    frame=pd.DataFrame(rows)
    expected={(m,b,1) for m in METHODS for b in MODELS}
    observed=list(zip(frame.method,frame.backbone,frame.seed))
    assert len(observed)==len(set(observed))==18 and set(observed)==expected
    assert frame.source_session.nunique()==12
    frame=frame.sort_values(['method','backbone']).reset_index(drop=True)
    frame.to_csv(OUT/'audited_metrics.csv',index=False)
    report={'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'sessions':12,'unique_conditions':18,'failures':0,'original_data_hashes':common_hashes,'edited_hashes_by_method':edited,'checks':checks,'scope':'Committed manifests, recorded hashes, CSV values and final logs; no full reranking of remote top-k files or remote checkpoint download.'}
    (OUT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: 12 sessions / 18 conditions; datasets, edit accounting, shared hyperparameters, restored checkpoints and evaluation records agree.')

if __name__=='__main__':main()
