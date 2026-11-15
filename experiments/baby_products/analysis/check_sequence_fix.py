import subprocess,types,pandas as pd,json
from pathlib import Path
import argparse
root=Path(__file__).resolve().parents[3]
parser=argparse.ArgumentParser(description='Check the limited effect of the uniform_prune SASRec sequence fix.')
parser.add_argument('--edited-train', type=Path, default=root/'runs/baby_products/interventions/uniform_prune-s1/train_edited.csv')
args_cli=parser.parse_args()
mods=[]
for ref in ['9cf11dda8828b9aabf1a92ebcd8284789b05da2e','9a6af506111f0dec3421f71347b54ed6cbe58610']:
 src=subprocess.check_output(['git','show',ref+':src/sequences.py'],cwd=root,text=True)
 mod=types.ModuleType('sequence_check');exec(compile(src,ref,'exec'),mod.__dict__);mods.append(mod)
args={'dtype':{'user_id':str,'item_id':str}}
data=root/'data/amazon_baby_products'
valid=pd.read_csv(data/'valid.csv',**args);test=pd.read_csv(data/'test.csv',**args)
results={}
for method,path in [('baseline',data/'train.csv'),('uniform_prune',args_cli.edited_train)]:
 tr=pd.read_csv(path,**args)
 old,new=[m.build_sequences(tr,valid,test) for m in mods]
 for split in ['train','valid']:pd.testing.assert_frame_equal(old[split],new[split])
 existing=new['test'][new['test'].user_id.isin(old['test'].user_id)].reset_index(drop=True)
 pd.testing.assert_frame_equal(old['test'],existing)
 extra=new['test'][~new['test'].user_id.isin(old['test'].user_id)]
 if method=='baseline':assert len(extra)==0
 else:assert len(extra)==4
 results[method]={'train_equal':True,'valid_equal':True,'existing_test_equal':True,'old_test_rows':len(old['test']),'new_test_rows':len(new['test']),'added_test_users':len(extra),'train_rows':len(new['train']),'valid_rows':len(new['valid'])}
 print(method,results[method],flush=True)
Path(__file__).with_name('sequence-check.json').write_text(json.dumps(results,indent=2)+'\n')
