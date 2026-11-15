"""Hand-calculated protocol cases for A; L must validate independently."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from apply_methods import edit
from common import csv, ordered, sha
from evaluation import auc, candidate_metrics, popularity_metrics, response_metrics
from models import SequenceExamples, Scorer, histories, make_model, resolved_config
from prepare import train_artifacts
from run_experiments import audit_queue,queue

def frame():
    rows=[]
    for u in range(1,9):
        for j in range(12):
            rows.append(dict(user_id=u,item_id=1+(u+j)%25,timestamp=1649600000000+j*1000,
                date=20220411,label=1,rating=1,is_rand=0,tab=1,event_id=f'e{u}:{j:03}'))
    return ordered(pd.DataFrame(rows))

def test_auc_ties_weights_single_class():
    d=pd.DataFrame({'user_id':[1,1,2,2,2,3], 'label':[1,0,1,0,0,1]})
    s=np.array([0,0,3,2,1,-3]); m=response_metrics(d,s)
    assert m['user_weighted_auc']==pytest.approx(.8)
    assert m['macro_user_auc']==pytest.approx(.75)
    assert m['auc_users']==2 and m['auc_events']==5
    assert m['auc_excluded_users']==1 and m['auc_excluded_events']==1
    assert auc([1,0],[0,0])==.5
    assert auc([1,1],[2,3]) is None
    assert auc([1,0,1],[3,2,1])==.5

def test_candidate_repeat_any_tie_small_k():
    d=pd.DataFrame({'user_id':[1,1,1,2], 'item_id':[1,1,2,3], 'label':[0,1,0,0]})
    m=candidate_metrics(d,np.zeros(4))
    assert m['unique_pairs']==3 and m['positive_users']==1 and m['excluded_no_positive_users']==1
    assert m['at_k']['10']==dict(Recall=1.,NDCG=1.,support=1)
    assert m['candidate_count_quantiles']['1']==2

def test_full_popularity_includes_unexposed_items():
    # Exposure counts [2,0,0,0] => Gini .75; denominator all four fixed vocabulary items.
    top=np.array([[1],[1]]); pop=np.array([0,5,3,2,1]); head=np.array([False,True,False,False,False])
    m=popularity_metrics(top,pop,head)['10']
    assert m['Gini']==pytest.approx(.75); assert m['Coverage']==.25
    assert m['ARP']==5 and m['APLT']==0 and m['slots']==2

@pytest.mark.parametrize('method',['baseline','random_drop','uniform_prune','repeat_add','random_add','coserec'])
def test_edit_budget_and_train_only_negatives(method):
    d=frame(); neg=pd.DataFrame({'user_id':[1,2], 'item_id':[25,25]})
    a,k=edit(d,neg,25,method); b,_=edit(d,neg,25,method)
    pd.testing.assert_frame_equal(a,b)
    expected=0 if method=='baseline' else 4
    assert k==expected
    removed=set(d.event_id)-set(a.event_id); added=a[~a.event_id.isin(d.event_id)]
    assert len(removed)+len(added)==expected and a.event_id.is_unique
    if method in ['random_add','coserec']:
        banned=set(map(tuple,neg.to_numpy()))|set(map(tuple,d[['user_id','item_id']].to_numpy()))
        assert not any(x in banned for x in map(tuple,added[['user_id','item_id']].to_numpy()))
        spans=d.groupby('user_id').timestamp.agg(['min','max'])
        for r in added.itertuples(): assert spans.at[r.user_id,'min']<=r.timestamp<=spans.at[r.user_id,'max']
    if method=='repeat_add':
        assert len(a[['user_id','item_id']].drop_duplicates())==len(d[['user_id','item_id']].drop_duplicates())
        assert set(added.timestamp)<=set(d.timestamp)

def test_insufficient_augmentation_fails():
    d=frame(); banned=pd.MultiIndex.from_product([range(1,9),range(1,26)]).to_frame(index=False)
    banned.columns=['user_id','item_id']
    with pytest.raises(RuntimeError,match='insufficient'): edit(d,banned,25,'random_add')

def test_mapping_train_only_and_zero_response_preserved(tmp_path):
    d=frame().drop(columns='rating'); d.loc[1,'label']=0
    mapping,stats=train_artifacts(d,tmp_path)
    assert stats['users']==8 and stats['positive_events']==95
    warm=mapping(d); assert len(warm)==96 and (warm.label==0).sum()==1
    future=d.copy(); future['user_id']=99; future['item_id']=999; future['label']=0
    assert mapping(future).empty
    before=sha(tmp_path/'train_only/train.csv'); future['label']=1
    assert mapping(future).empty and sha(tmp_path/'train_only/train.csv')==before

def test_sasrec_cutoff_prefix_padding_and_empty_fallback():
    d=frame(); d=d[d.user_id!=8].reset_index(drop=True)
    arr,lens=histories(d,8,5)
    assert lens[8]==0 and (arr[8]==0).all()
    assert arr[1].tolist()==d[d.user_id==1].item_id.to_list()[-5:]
    examples=SequenceExamples(d,5); b=examples.batch(np.array([0,1]),'cpu')
    assert b['item_length'].tolist()==[1,2]
    seq=d[d.user_id==1].item_id.to_list()
    assert b['item_id'].tolist()==seq[1:3]
    assert b['item_id_list'][0].tolist()==[seq[0],0]
    c=resolved_config('SASRec'); model=make_model('SASRec',d,8,25,c); scorer=Scorer(model,'SASRec',d,8,c)
    future=pd.DataFrame({'user_id':[1,1,8,8],'item_id':[1,2,1,2],'label':[0,1,0,1]})
    s=scorer.events(future); future.label=1-future.label
    assert np.array_equal(s,scorer.events(future)) and np.array_equal(s[-2:],[0,0])
    assert scorer.top(8,25,3)[7].tolist()==[1,2,3]

@pytest.mark.parametrize('name',['BPR','LightGCN'])
def test_mf_empty_history_and_checkpoint_roundtrip(name,tmp_path):
    d=frame(); d=d[d.user_id!=8].reset_index(drop=True); c=resolved_config(name)
    a=make_model(name,d,8,25,c); x=pd.DataFrame({'user_id':[1,8],'item_id':[2,2]})
    s=Scorer(a,name,d,8,c).events(x); assert s[1]==0
    torch.save(a.state_dict(),tmp_path/'model.pth')
    b=make_model(name,d,8,25,c); b.load_state_dict(torch.load(tmp_path/'model.pth',weights_only=True))
    assert np.array_equal(s,Scorer(b,name,d,8,c).events(x))

def test_queue_exact_18_and_session_a_only_two():
    runs=audit_queue(); assert len(runs)==18
    assert [(r['method'],r['model']) for r in queue('A')]==[('baseline','BPR'),('baseline','LightGCN')]

def test_strict_tie_patience_keeps_first_checkpoint(tmp_path):
    from train import fit
    d=frame(); valid=d[['user_id','item_id','label']].copy()
    valid['label']=valid.groupby('user_id').cumcount()%2
    c=resolved_config('BPR'); c['learning_rate']=0.0
    model=make_model('BPR',d,8,25,c)
    epoch,score,log=fit(model,'BPR',d,valid,8,25,c,tmp_path)
    assert epoch==5 and len(log)==30 # 5 first-best, then ties 10/15/20/25/30.
    checkpoint=torch.load(tmp_path/'best.pth',weights_only=True)
    assert checkpoint['epoch']==5 and log[-1]['consecutive_nonimprovements']==5

def test_adapter_opens_only_train_inputs_even_when_future_changes(tmp_path,monkeypatch):
    import apply_methods
    train_dir=tmp_path/'train_only'; train_dir.mkdir()
    csv(frame(),train_dir/'train.csv')
    csv(pd.DataFrame({'user_id':[1], 'item_id':[25]}),train_dir/'forbidden_pairs.csv')
    csv(pd.DataFrame({'item_id':range(1,26)}),train_dir/'items.csv')
    csv(pd.DataFrame({'user_id':range(1,9)}),train_dir/'users.csv')
    original=apply_methods.read; opened=[]
    def train_only_read(path):
        assert Path(path).parent==train_dir
        opened.append(Path(path).name)
        return original(path)
    monkeypatch.setattr(apply_methods,'read',train_only_read)
    (tmp_path/'random_test.csv').write_text('sentinel initial future labels\n')
    a=apply_methods.apply(train_dir,tmp_path/'first')
    (tmp_path/'random_test.csv').write_text('entirely different users/items/labels\n')
    b=apply_methods.apply(train_dir,tmp_path/'second')
    assert [a[k]['edited_sha256'] for k in a]==[b[k]['edited_sha256'] for k in b]
    assert set(opened)=={'train.csv','forbidden_pairs.csv','items.csv','users.csv'}

def test_unready_lock_and_input_mutation_rejected(tmp_path,monkeypatch):
    import protocol_lock
    fake={'ready':False,'code':{'code.py':'a'},'inputs':{'train':'old'},'packages':{}}
    p=tmp_path/'lock.json'; p.write_text(json.dumps(fake))
    with pytest.raises(ValueError,match='ready=false'): protocol_lock.verify(p)
    monkeypatch.setattr(protocol_lock,'identity',lambda *a:{'code':{'code.py':'a'},'inputs':{'train':'mutated'},'packages':{}})
    with pytest.raises(ValueError,match='inputs mismatch'): protocol_lock.verify(p,require_ready=False)

def test_concurrent_queue_rejected_without_training(tmp_path,monkeypatch):
    import fcntl,run_experiments
    monkeypatch.setattr(run_experiments,'RUNTIME',tmp_path)
    monkeypatch.setattr(sys,'argv',['queue','--shard','A','--smoke'])
    with (tmp_path/'.machine-queue.lock').open('w') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(SystemExit,match='another Pure queue'): run_experiments.main()
