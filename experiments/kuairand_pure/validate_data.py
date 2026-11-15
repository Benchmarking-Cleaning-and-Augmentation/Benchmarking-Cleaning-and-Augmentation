"""Real-data audit AFTER editing; future overlap is counted, never used as a filter."""
import argparse, json
from pathlib import Path
import numpy as np
from common import DATA, HERE, RUNTIME, read, save_json, sha
from models import histories
from evaluation import response_metrics

def validate(data=DATA,edits=RUNTIME/'edits'):
    meta=json.loads((data/'manifest.json').read_text()); train=read(data/'train_only/train.csv')
    users=read(data/'train_only/users.csv'); items=read(data/'train_only/items.csv')
    negatives=read(data/'train_only/forbidden_pairs.csv')
    forbidden=set(map(tuple,negatives[['user_id','item_id']].to_numpy()))
    original_ids=set(train.event_id); ledger={}; event_ids=set(original_ids)
    assert len(users)==meta['eligible']['users'] and len(items)==meta['eligible']['items']
    assert train.label.eq(1).all() and train.event_id.is_unique
    futures={}
    for source in ['standard_valid','standard_test','random_test']:
        d=read(data/(source+'.csv')); assert d.event_id.is_unique
        assert not event_ids.intersection(d.event_id); event_ids.update(d.event_id)
        assert d.label.isin([0,1]).all() and d.label.nunique()==2
        assert d.user_id.isin(users.user_id).all() and d.item_id.isin(items.item_id).all()
        assert sha(data/(source+'.csv'))==meta['splits'][source]['sha256']
        futures[source]=d
        ledger[source]=response_metrics(d,np.zeros(len(d)))
        if source=='standard_valid': assert ledger[source]['auc_users']>0
    before={p:sha(p) for p in edits.rglob('*.csv')}
    pairs=set(map(tuple,train[['user_id','item_id']].to_numpy())); methods={}
    for method in ['baseline','random_drop','random_add','repeat_add','uniform_prune','coserec']:
        d=read(edits/method/'train_edited.csv'); added=d[~d.event_id.isin(original_ids)]
        m=json.loads((edits/method/'manifest.json').read_text())
        assert m['edited_sha256']==sha(edits/method/'train_edited.csv')
        assert len(original_ids-set(d.event_id))+len(added)==m['budget']
        if method in ['random_add','coserec']:
            assert not (set(map(tuple,added[['user_id','item_id']].to_numpy()))&(pairs|forbidden))
        _,lengths=histories(d,len(users))
        assert int((lengths[1:]==0).sum())==m['empty_history_users']
        methods[method]={'edited_sha256':m['edited_sha256'],'empty_history_users':m['empty_history_users'],'budget':m['budget'],
            'posthoc_future_pair_overlap':{}}
        ap=set(map(tuple,added[['user_id','item_id']].to_numpy()))
        for source,f in futures.items():
            fp=set(map(tuple,f[['user_id','item_id']].to_numpy())); positive=set(map(tuple,f[f.label==1][['user_id','item_id']].to_numpy()))
            methods[method]['posthoc_future_pair_overlap'][source]={'synthetic_pairs_observed_later':len(ap&fp),'synthetic_pairs_with_later_positive':len(ap&positive)}
    assert before=={p:sha(p) for p in edits.rglob('*.csv')}
    return {'passed':True,'supports':ledger,'methods':methods,'all_edit_hashes_unchanged_after_future_audit':True,
        'test_usage':'posthoc overlap/support audit only; no future-pair exclusion or labels supplied to editing'}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=HERE/'validation/data-audit.json'); a=p.parse_args()
    value=validate(); save_json(a.out,value); print(json.dumps(value,indent=2))
