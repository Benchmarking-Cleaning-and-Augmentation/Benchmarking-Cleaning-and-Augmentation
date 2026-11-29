from pathlib import Path
import os,sys,json,hashlib,csv,enum
os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
ROOT=Path('/workspace/experiment')
CODE=ROOT/'code/Benchmarking-Cleaning-and-Augmentation-yeji'
sys.path.insert(0,str(CODE/'src'))
import _compat
_compat.patch_recbole()
import torch,numpy as np,pandas as pd
from recbole.data import create_dataset,data_preparation
from recbole.utils import get_model,init_seed
from run_backbone import export_topk

def default(v):
 if isinstance(v,enum.Enum):return v.name
 if isinstance(v,np.generic):return v.item()
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,(Path,torch.device)):return str(v)
 raise TypeError(type(v).__name__)
def dump(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=default))

truth=pd.read_csv(ROOT/'original/amazon_video_games/test.csv',dtype={'user_id':str,'item_id':str})
users=sorted(truth.user_id.unique().tolist())
sample_users=[users[i] for i in np.linspace(0,len(users)-1,64,dtype=int)]
for seed in [1,2,3]:
 run=ROOT/f'runs/video_games_hsd_lightgcn_s{seed}'
 manifest=json.loads((run/'manifest.json').read_text())
 cp=next((run/'recbole_ckpt').glob('*.pth'))
 checkpoint=torch.load(cp,map_location='cpu',weights_only=False)
 cfg=checkpoint['config']
 assert int(cfg['seed'])==seed
 assert checkpoint['epoch']==manifest['best_epoch']
 assert checkpoint['best_valid_score']==manifest['best_valid_score']
 assert cfg['model']==manifest['backbone']=='LightGCN'
 assert str(cfg['device'])=='cpu'
 init_seed(cfg['seed'],cfg['reproducibility'])
 dataset=create_dataset(cfg)
 train,valid,test=data_preparation(cfg,dataset)
 model=get_model('LightGCN')(cfg,train.dataset).to('cpu')
 model.load_state_dict(checkpoint['state_dict'])
 model.load_other_parameter(checkpoint.get('other_parameter'))
 model.eval()
 with torch.no_grad():
  expected=export_topk(model,test,dataset,sample_users,k=50,device='cpu',batch=512)
 actual=[]
 total=0; observed_users=[];rank_ok=True;unique_ok=True
 for frame in pd.read_csv(run/'topk.csv',dtype={'user_id':str,'item_id':str},chunksize=500000):
  assert len(frame)%50==0
  ids=frame.user_id.to_numpy().reshape(-1,50)
  ranks=frame['rank'].to_numpy().reshape(-1,50)
  items=frame.item_id.to_numpy().reshape(-1,50)
  assert np.all(ids==ids[:,0,None])
  assert np.all(ranks==np.arange(1,51))
  assert all(len(set(row))==50 for row in items)
  observed_users.extend(ids[:,0].tolist())
  actual.append(frame.loc[frame.user_id.isin(sample_users)])
  total+=len(frame)
 assert observed_users==users
 actual=pd.concat(actual,ignore_index=True).sort_values(['user_id','rank']).reset_index(drop=True)
 expected=expected.sort_values(['user_id','rank']).reset_index(drop=True)
 pd.testing.assert_frame_equal(actual,expected)
 config=dict(cfg.final_config_dict)
 dump(Path('/workspace/hsd_github_upload/audit')/f'resolved-config-s{seed}.json',config)
 report={'seed':seed,'hsd_generation_seed':1,'backbone_training_seed':int(cfg['seed']),'checkpoint':str(cp),'checkpoint_epoch_zero_based':checkpoint['epoch'],'best_valid_score':checkpoint['best_valid_score'],'exported_users':len(observed_users),'exported_rows':total,'exported_k':50,'all_users_match_original_test':True,'all_ranks_1_to_50':True,'no_duplicate_items_per_user':True,'sample_checkpoint_reexport_users':len(sample_users),'sample_checkpoint_reexport_rows':len(expected),'sample_checkpoint_reexport_exact_match':True,'verification_scope':'All recommendation lists structurally checked; exact checkpoint re-export comparison for 64 users spanning the sorted test-user list. No retraining.','model_state_shapes':{k:list(v.shape) for k,v in checkpoint['state_dict'].items()}}
 dump(Path('/workspace/hsd_github_upload/audit')/f'checkpoint-export-verification-s{seed}.json',report)
 print('VERIFIED seed',seed,'epoch',checkpoint['epoch'],'users',len(users),'checkpoint sample exact match',len(sample_users),flush=True)
 del model,dataset,train,valid,test,checkpoint,actual,expected
