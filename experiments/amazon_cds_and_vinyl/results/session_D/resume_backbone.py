"""Recovery wrapper: unchanged frozen runner/config; restore training state on interruption."""
import os,sys,json,random,shutil,runpy
from pathlib import Path
ROOT=Path(__file__).resolve().parent;CODE=ROOT/'coserec/method_coserec'
sys.path.insert(0,str(CODE/'src'))
import _compat
import torch,numpy as np
from recbole.trainer import Trainer
source=Path(os.environ['CDS_D_RESUME_CHECKPOINT'])
original_fit=Trainer.fit

def fit(self,train_data,valid_data=None,verbose=True,saved=True,show_progress=False,callback_fn=None):
 c=torch.load(source,map_location=self.device,weights_only=False)
 keys=['model','seed','epochs','eval_step','stopping_step','valid_metric','train_batch_size','eval_batch_size','embedding_size','learning_rate']
 for k in keys:
  assert str(c['config'][k])==str(self.config[k]),(k,c['config'][k],self.config[k])
 self.model.load_state_dict(c['state_dict']);self.model.load_other_parameter(c.get('other_parameter'))
 self.optimizer.load_state_dict(c['optimizer']);self.start_epoch=int(c['epoch'])+1
 self.cur_step=c['cur_step'];self.best_valid_score=c['best_valid_score']
 self.best_valid_result=c.get('best_valid_result') or {'ndcg@20':self.best_valid_score}
 out=Path(self.config['checkpoint_dir']);out.mkdir(parents=True,exist_ok=True)
 best=Path(c.get('best_checkpoint_path',str(source)))
 if not best.exists() and (source.parent/best.name).exists():best=source.parent/best.name
 target=out/'best-resumed.pth'
 if best.resolve()!=target.resolve():shutil.copyfile(best,target)
 self.saved_model_file=str(target)
 def loader_rng(loader):
  ans={}
  for name,obj in [('loader',loader),('sampler',getattr(loader,'sampler',None))]:
   gen=getattr(obj,'generator',None)
   if isinstance(gen,torch.Generator):ans[name]=gen.get_state()
  return ans
 def restore_loader(loader,states):
  for name,obj in [('loader',loader),('sampler',getattr(loader,'sampler',None))]:
   gen=getattr(obj,'generator',None)
   if name in states and isinstance(gen,torch.Generator):gen.set_state(states[name].cpu())
 rng=c.get('recovery_rng')
 if rng:
  random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'].cpu())
  restore_loader(train_data,rng.get('train_loader',{}));restore_loader(valid_data,rng.get('valid_loader',{}))
 limitation=None if rng else 'Original checkpoint omitted RNG states; model/optimizer/early-stop restored, RNG and loaders initialized with seed 1. Bitwise uninterrupted equivalence cannot be claimed.'
 info={'source':str(source),'source_epoch':int(c['epoch']),'resume_epoch':self.start_epoch,'optimizer_restored':True,'cur_step':self.cur_step,'best_valid_score':self.best_valid_score,'rng_restored':bool(rng),'limitation':limitation,'best_checkpoint_path':str(target)}
 (out.parent/'resume-restoration.json').write_text(json.dumps(info,indent=2)+'\n');print('RESUME '+json.dumps(info),flush=True)
 last=[None];last_saved=[None]
 def recovery(epoch):
  if epoch is None or epoch==last_saved[0]:return
  best_live=Path(self.saved_model_file)
  protected=out/f'recovery-best-{best_live.stat().st_mtime_ns}.pth'
  if not protected.exists():
   best_tmp=protected.with_suffix('.tmp');shutil.copyfile(best_live,best_tmp);best_tmp.replace(protected)
  state={'config':self.config,'epoch':epoch,'cur_step':self.cur_step,'best_valid_score':self.best_valid_score,'best_valid_result':self.best_valid_result,'state_dict':self.model.state_dict(),'other_parameter':self.model.other_parameter(),'optimizer':self.optimizer.state_dict(),'best_checkpoint_path':str(protected),'recovery_rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'train_loader':loader_rng(train_data),'valid_loader':loader_rng(valid_data)},'resume_limitation':limitation or c.get('resume_limitation')}
  path=out/'recovery_latest.pth';tmp=out/'recovery_latest.tmp';torch.save(state,tmp,pickle_protocol=4);tmp.replace(path);last_saved[0]=epoch
  for old in out.glob('recovery-best-*.pth'):
   if old!=protected:old.unlink()
  (out.parent/'resume-progress.json').write_text(json.dumps({'last_complete_epoch':epoch,'best_valid_score':self.best_valid_score,'cur_step':self.cur_step,'checkpoint':str(path)})+'\n')
 old_epoch=self._train_epoch
 def epoch(data,idx,*a,**kw):
  recovery(last[0]);result=old_epoch(data,idx,*a,**kw);last[0]=idx;return result
 self._train_epoch=epoch
 def callback(idx,score):
  recovery(idx)
  if callback_fn:callback_fn(idx,score)
 try:
  if self.start_epoch>=self.epochs or self.cur_step>self.stopping_step:
   print('Recovered terminal training state; exporting saved best checkpoint.',flush=True)
   return self.best_valid_score,self.best_valid_result
  result=original_fit(self,train_data,valid_data,verbose,saved,show_progress,callback)
  recovery(last[0]);return result
 finally:self._train_epoch=old_epoch
Trainer.fit=fit
runpy.run_path(str(CODE/'src/run_backbone.py'),run_name='__main__')
