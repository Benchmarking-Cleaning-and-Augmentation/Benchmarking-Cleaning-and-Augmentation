"""Run the original backbone CLI, adding atomic epoch checkpoints with RNG state."""
import json, os, pathlib, random, runpy, sys, time
ROOT=pathlib.Path(__file__).resolve().parent
SCRIPT=ROOT/'Benchmarking-Cleaning-and-Augmentation-yeji/src/run_backbone.py'
sys.path.insert(0,str(SCRIPT.parent))
import _compat
import numpy as np
import torch
from recbole.trainer import Trainer

original_fit=Trainer.fit
original_save=Trainer._save_checkpoint

def atomic_save(self,epoch,verbose=True,**kwargs):
    target=pathlib.Path(kwargs.pop('saved_model_file',self.saved_model_file))
    tmp=target.with_name(target.name+'.atomic.tmp')
    try:
        original_save(self,epoch,verbose=False,saved_model_file=str(tmp),**kwargs)
        os.replace(tmp,target)
    finally:
        if tmp.exists():tmp.unlink()
    if verbose:self.logger.info('Saving current: %s',target)

Trainer._save_checkpoint=atomic_save

def fit_with_recovery(self,train_data,valid_data=None,verbose=True,saved=True,show_progress=False,callback_fn=None):
    run=pathlib.Path(self.config['checkpoint_dir']).parent
    latest=run/'recovery_latest.pth'
    progress=run/'recovery_progress.json'
    prior_seconds=0.0
    restore=None
    if latest.exists():
        restore=torch.load(latest,map_location='cpu',weights_only=False)
        assert restore['seed']==self.config['seed'] and restore['model']==self.config['model']
        self.start_epoch=restore['epoch']+1
        self.cur_step=restore['cur_step']
        self.best_valid_score=restore['best_valid_score']
        self.best_valid_result=restore['best_valid_result']
        self.saved_model_file=restore['best_checkpoint_path']
        assert pathlib.Path(self.saved_model_file).is_file()
        self.model.load_state_dict(restore['state_dict'])
        self.model.load_other_parameter(restore['other_parameter'])
        self.optimizer.load_state_dict(restore['optimizer'])
        self.train_loss_dict=restore['train_loss_dict']
        for name,loader in [('train',train_data),('valid',valid_data)]:
            if loader is not None and name in restore['loader_rng']:
                loader.generator.set_state(restore['loader_rng'][name])
        random.setstate(restore['python_rng'])
        np.random.set_state(restore['numpy_rng'])
        torch.set_rng_state(restore['torch_rng'])
        prior_seconds=restore['fit_active_seconds']
        print(f'Exact recovery: continuing after epoch {restore["epoch"]+1} with saved optimizer and RNG states',flush=True)
        if restore['training_complete']:
            return self.best_valid_score,self.best_valid_result
    started=time.perf_counter()
    def checkpoint(epoch,score):
        if callback_fn is not None:callback_fn(epoch,score)
        elapsed=prior_seconds+time.perf_counter()-started
        complete=self.cur_step>self.stopping_step or epoch+1>=self.epochs
        payload={
            'version':1,'seed':self.config['seed'],'model':self.config['model'],
            'epoch':epoch,'cur_step':self.cur_step,'best_valid_score':self.best_valid_score,
            'best_valid_result':self.best_valid_result,'best_checkpoint_path':self.saved_model_file,
            'state_dict':self.model.state_dict(),'other_parameter':self.model.other_parameter(),
            'optimizer':self.optimizer.state_dict(),'train_loss_dict':self.train_loss_dict,
            'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
            'loader_rng':{name:loader.generator.get_state() for name,loader in [('train',train_data),('valid',valid_data)] if loader is not None},
            'fit_active_seconds':elapsed,'training_complete':complete,
        }
        tmp=latest.with_suffix('.pth.tmp')
        torch.save(payload,tmp,pickle_protocol=4);os.replace(tmp,latest)
        state={'epoch_completed':epoch+1,'seed':self.config['seed'],'valid_score':float(score),
               'best_valid_score':float(self.best_valid_score),'cur_step':self.cur_step,
               'fit_active_seconds':elapsed,'training_complete':complete}
        ptmp=progress.with_suffix('.json.tmp');ptmp.write_text(json.dumps(state,indent=2));os.replace(ptmp,progress)
        print(f'Recovery checkpoint saved after epoch {epoch+1}; RNG and loader order included',flush=True)
        if os.environ.get('RECOVERY_TEST_STOP_AFTER_EPOCH')==str(epoch+1):os._exit(91)
    return original_fit(self,train_data,valid_data,verbose,saved,show_progress,checkpoint)

Trainer.fit=fit_with_recovery
sys.argv=[str(SCRIPT),*sys.argv[1:]]
runpy.run_path(str(SCRIPT),run_name='__main__')
