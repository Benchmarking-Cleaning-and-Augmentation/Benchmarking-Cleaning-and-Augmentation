"""Behavioral parity of the seed-only adapter against reviewed Pure execution."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd,pytest,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pure_engine as repeated
import train as original
from repeat_common import jobs
from common import csv,save_json,sha
from models import resolved_config

def fixture(tmp):
    data=tmp/'data';edits=tmp/'edits';(data/'train_only').mkdir(parents=True);(edits/'baseline').mkdir(parents=True)
    rows=[]
    for u in range(1,5):
        for j in range(8):rows.append({'user_id':u,'item_id':1+(u+j)%12,'timestamp':j,'event_id':f'{u}:{j}','label':1,'rating':1,'tab':1})
    d=pd.DataFrame(rows);csv(d,edits/'baseline/train_edited.csv')
    save_json(edits/'baseline/manifest.json',{'budget':0})
    for source in ['standard_valid','standard_test','random_test']:
        f=d.copy();f['label']=f.groupby('user_id').cumcount()%2;csv(f,data/(source+'.csv'))
    csv(pd.DataFrame({'user_id':range(1,5)}),data/'train_only/users.csv');csv(pd.DataFrame({'item_id':range(1,13)}),data/'train_only/items.csv')
    csv(pd.DataFrame({'item_id':range(1,13),'popularity':range(12,0,-1),'head':[True,True]+[False]*10}),data/'train_only/popularity.csv')
    save_json(data/'manifest.json',{'test_fixture':True});return data,edits

@pytest.mark.parametrize('model',['BPR','LightGCN'])
def test_reviewed_seed1_parity_and_seed2_reproducibility(tmp_path,monkeypatch,model):
    def c(name,device='cpu'):
        value=resolved_config(name,device);value['epochs']=5;return value
    monkeypatch.setattr(original,'resolved_config',c);monkeypatch.setattr(repeated,'resolved_config',c)
    data,edits=fixture(tmp_path)
    a=tmp_path/'original';b=tmp_path/'repeated1';cpath=tmp_path/'repeated2';dpath=tmp_path/'repeated2-again'
    original.execute(model,'baseline',data,edits,a,smoke=True)
    repeated.execute(model,'baseline',data,edits,b,smoke=True,seed=1)
    repeated.execute(model,'baseline',data,edits,cpath,smoke=True,seed=2)
    repeated.execute(model,'baseline',data,edits,dpath,smoke=True,seed=2)
    states=[torch.load(p/'best.pth',weights_only=True)['state_dict'] for p in [a,b,cpath,dpath]]
    assert all(torch.equal(states[0][key],states[1][key]) for key in states[0])
    assert all(torch.equal(states[2][key],states[3][key]) for key in states[2])
    assert any(not torch.equal(states[0][key],states[2][key]) for key in states[0])
    assert json.loads((a/'metrics.json').read_text())==json.loads((b/'metrics.json').read_text())
    assert json.loads((cpath/'metrics.json').read_text())==json.loads((dpath/'metrics.json').read_text())
    for p in [b,cpath,dpath]:
        m=json.loads((p/'manifest.json').read_text());actual=json.loads((p/'resolved_config.json').read_text())
        assert m['seed']==actual['seed']
        expected=json.loads((a/'resolved_config.json').read_text()); expected['seed']=actual['seed'];assert actual==expected
        assert set(pd.read_csv(p/'metrics.csv').seed)=={actual['seed']}
        for source in ['standard_valid','standard_test','random_test']:
            x=pd.read_csv(a/(source+'-scores.csv.gz'));y=pd.read_csv(p/(source+'-scores.csv.gz'))
            pd.testing.assert_frame_equal(x.drop(columns='score'),y.drop(columns='score'))
        assert m['evaluation_completed'] and m['training_completed']
    pd.testing.assert_frame_equal(pd.read_csv(a/'top50.csv.gz'),pd.read_csv(b/'top50.csv.gz'))

def test_scope_and_order():
    plan=jobs();assert len(plan)==8
    assert {j['seed'] for j in plan}=={2,3}
    assert {j['model'] for j in plan}=={'BPR','LightGCN'}
    assert all(j['method']=='baseline' for j in plan)
    assert [j['dataset'] for j in plan]==['kuairand_pure']*4+['baby_products']*4
    assert len({(j['dataset'],j['model'],j['seed']) for j in plan})==8
