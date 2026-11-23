"""Resume the unchanged shared backbone entry point with native RecBole state restore."""
import os,sys,runpy,json,random,hashlib
from pathlib import Path
import numpy as np
B=Path('/workspace/cds_G_retry');C=B/'code/method_coserec';R=B/'runs/uniform_prune-5pct-SASRec-s1'
sys.path.insert(0,str(C/'src'))
import _compat
import torch
from recbole.trainer import Trainer
RECOVERY=B/'recovery/latest.pth'
SOURCE=Path(os.environ['CDS_G_RESUME_CHECKPOINT'])
BEST=R/'recbole_ckpt/SASRec-resumed-best.pth'
SESSION=Path(os.environ.get('CDS_G_RESUME_SESSION_DIR',str(B/'recovery/session_001')))
EXPECTED=json.loads((SESSION/'preflight.json').read_text())
base_fit=Trainer.fit
base_train_epoch=Trainer._train_epoch

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_json(p,obj):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,default=str));tmp.replace(p)

def loader_rng(loader):
 g=getattr(loader,'generator',None)
 return g.get_state() if g is not None else None

def save_recovery(trainer,train_data,valid_data,epoch):
 state={'config':trainer.config,'epoch':int(epoch),'cur_step':trainer.cur_step,'best_valid_score':trainer.best_valid_score,'state_dict':trainer.model.state_dict(),'other_parameter':trainer.model.other_parameter(),'optimizer':trainer.optimizer.state_dict(),'best_valid_result':trainer.best_valid_result,'best_checkpoint_path':str(BEST),'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'train_loader':loader_rng(train_data),'valid_loader':loader_rng(valid_data)}}
 tmp=RECOVERY.with_suffix('.tmp');torch.save(state,tmp,pickle_protocol=4);tmp.replace(RECOVERY)
 atomic_json(B/'recovery/latest.json',{'epoch_zero_based':epoch,'resume_next_epoch_zero_based':epoch+1,'best_valid_score':trainer.best_valid_score,'cur_step':trainer.cur_step,'best_checkpoint_path':str(BEST),'rng_saved':True})
 print(f'RECOVERY SAVED completed_epoch={epoch} next_epoch={epoch+1}',flush=True)

def resumed_fit(self,train_data,valid_data=None,*args,**kwargs):
 cp=torch.load(SOURCE,map_location='cpu',weights_only=False)
 assert sha(R/'train_edited.csv')==EXPECTED['train_edited_sha256']
 for name,expected in EXPECTED['atomic_sha256'].items():assert sha(R/'recbole_data/bench'/name)==expected,name
 for key,value in EXPECTED['training_settings'].items():assert self.config[key]==value,(key,self.config[key],value)
 old_load=torch.load
 def trusted_load(*a,**kw):kw.setdefault('weights_only',False);return old_load(*a,**kw)
 try:
  torch.load=trusted_load
  self.resume_checkpoint(SOURCE)
 finally:torch.load=old_load
 self.saved_model_file=str(BEST)
 self.best_valid_result=cp.get('best_valid_result') or {'ndcg@20':float(cp['best_valid_score'])}
 if 'rng' in cp:
  rng=cp['rng'];random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
  for loader,key in [(train_data,'train_loader'),(valid_data,'valid_loader')]:
   if rng.get(key) is not None:loader.generator.set_state(rng[key])
 self._recovery_train_loader=train_data;self._recovery_valid_loader=valid_data;self._recovery_last_epoch=None
 audit={'checkpoint':str(SOURCE),'start_epoch_zero_based':self.start_epoch,'best_valid_score':self.best_valid_score,'cur_step':self.cur_step,'optimizer_restored':True,'rng_restored':'rng' in cp,'atomic_files_unchanged':True,'settings_verified':EXPECTED['training_settings'],'best_checkpoint_path':str(BEST)}
 atomic_json(SESSION/'restored-state.json',audit)
 print('RESUME VERIFIED '+json.dumps(audit),flush=True)
 result=base_fit(self,train_data,valid_data,*args,**kwargs)
 if self._recovery_last_epoch is not None:save_recovery(self,train_data,valid_data,self._recovery_last_epoch)
 return result

def recoverable_train_epoch(self,train_data,epoch_idx,*args,**kwargs):
 if self._recovery_last_epoch is not None:save_recovery(self,self._recovery_train_loader,self._recovery_valid_loader,self._recovery_last_epoch)
 print(f'EPOCH START zero_based={epoch_idx}',flush=True)
 result=base_train_epoch(self,train_data,epoch_idx,*args,**kwargs)
 self._recovery_last_epoch=epoch_idx
 return result

Trainer.fit=resumed_fit
Trainer._train_epoch=recoverable_train_epoch
sys.argv=[str(C/'src/run_backbone.py'),*sys.argv[1:]]
runpy.run_path(str(C/'src/run_backbone.py'),run_name='__main__')
