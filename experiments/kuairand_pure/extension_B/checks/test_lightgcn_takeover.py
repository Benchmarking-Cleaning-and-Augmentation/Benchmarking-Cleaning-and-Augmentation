import contextlib,json,sys
from pathlib import Path
import pandas as pd,torch
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'experiments/seed_repeats/checks'))
sys.path.insert(0,str(ROOT/'experiments/kuairand_pure/extension_B'))
import takeover_lightgcn as takeover
from test_seed_repeats import fixture
from models import resolved_config

def test_lightgcn_seed_adapter_labels_and_restore(tmp_path,monkeypatch):
    def config(model,device='cpu'):
        c=resolved_config(model,device);c['epochs']=5;return c
    monkeypatch.setattr(takeover.train,'resolved_config',config)
    original=(takeover.train.resolved_config,takeover.train.save_json,takeover.train.flatten_metrics)
    data,edits=fixture(tmp_path);(edits/'baseline').rename(edits/'random_drop')
    states=[]
    for index,seed in enumerate([1,2,2,3]):
        run=tmp_path/f'run{index}'
        with takeover.labelled_training_seed(seed) if seed!=1 else contextlib.nullcontext():
            takeover.train.execute('LightGCN','random_drop',data,edits,run,smoke=True)
        assert (takeover.train.resolved_config,takeover.train.save_json,takeover.train.flatten_metrics)==original
        manifest=json.loads((run/'manifest.json').read_text())
        assert manifest['state']=='completed' and manifest['seed']==seed
        assert json.loads((run/'resolved_config.json').read_text())['seed']==seed
        assert set(pd.read_csv(run/'metrics.csv').seed)=={seed}
        states.append(torch.load(run/'best.pth',weights_only=True)['state_dict'])
        if index:
            a=pd.read_csv(tmp_path/'run0/random_test-scores.csv.gz').drop(columns='score')
            b=pd.read_csv(run/'random_test-scores.csv.gz').drop(columns='score')
            pd.testing.assert_frame_equal(a,b)
    assert all(torch.equal(states[1][k],states[2][k]) for k in states[1])
    assert any(not torch.equal(states[0][k],states[1][k]) for k in states[0])
    assert any(not torch.equal(states[1][k],states[3][k]) for k in states[1])

def test_only_three_pure_lightgcn_paths():
    for seed in [1,2,3]:
        name,run,result=takeover.paths(seed)
        assert name==f'random_drop-LightGCN-s{seed}'
        assert 'kuairand_pure' in str(run) and 'baby_products' not in str(run)
        assert result.name==('session_B' if seed==1 else 'extension_B')
