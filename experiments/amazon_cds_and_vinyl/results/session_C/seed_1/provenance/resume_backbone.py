"""Resume via hooks around the supplied, unchanged run_backbone.py and RecBole Trainer.

Hooks add state restoration, atomic recovery checkpoints, and a heartbeat.
The original training loop, losses, model selection, export and evaluator remain in use.
"""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import shutil
import sys
import threading
import time

BASE=Path('/workspace/cds_random_add_C')
CODE=BASE/'code/method_coserec'
RUN=BASE/'runs/random_add-5pct-LightGCN-s1'
RECOVERY=RUN/'resume_state'
RECOVERY.mkdir(exist_ok=True)
sys.path.insert(0,str(CODE/'src'))
import _compat
import numpy as np
import torch
from recbole.trainer import Trainer

SOURCE=Path(os.environ['CDS_C_RESUME_CHECKPOINT'])
BEST=RECOVERY/'best-resumed.pth'
LATEST=RECOVERY/'latest.pth'
PROGRESS=BASE/'resume-progress.json'
progress={'state':'initializing','pid':os.getpid(),'resume_checkpoint':str(SOURCE)}

def now():return dt.datetime.now(dt.timezone.utc).isoformat()

def write_json(p,obj):
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,default=str)+'\n');tmp.replace(p)

def pulse():
    while True:
        progress['heartbeat_at_utc']=now()
        try:
            progress['rss_kib']=int(next(x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmRSS:')).split()[1])
            write_json(PROGRESS,dict(progress))
        except OSError:pass
        time.sleep(30)

def atomic_save(obj,p):
    tmp=p.with_name(p.name+'.tmp')
    with tmp.open('wb') as f:
        torch.save(obj,f,pickle_protocol=4);f.flush();os.fsync(f.fileno())
    tmp.replace(p)

fit_original=Trainer.fit
train_original=Trainer._train_epoch
save_original=Trainer._save_checkpoint

def fit_resumed(self,train_data,valid_data=None,*args,**kwargs):
    checkpoint=torch.load(SOURCE,map_location='cpu',weights_only=False)
    expected={'model':'LightGCN','seed':1,'epochs':300,'eval_step':5,'stopping_step':4,
              'train_batch_size':2048,'eval_batch_size':4096,'embedding_size':64,'n_layers':2,
              'benchmark_filename':['train','valid','test']}
    for key,value in expected.items():
        assert self.config[key]==value,(key,self.config[key],value)
        assert checkpoint['config'][key]==self.config[key],key
    assert str(self.config['device'])=='cpu'
    self.model.load_state_dict(checkpoint['state_dict'])
    self.model.load_other_parameter(checkpoint.get('other_parameter'))
    self.optimizer.load_state_dict(checkpoint['optimizer'])
    self.start_epoch=int(checkpoint['epoch'])+1
    self.cur_step=int(checkpoint['cur_step'])
    self.best_valid_score=float(checkpoint['best_valid_score'])
    self.best_valid_result=checkpoint.get('best_valid_result') or {'ndcg@20':self.best_valid_score}
    self.train_loss_dict=checkpoint.get('train_loss_dict',{})
    # Never overwrite the supplied checkpoint, which is also preserved as a download.
    source_best=Path(checkpoint.get('best_checkpoint_path',str(SOURCE)))
    if source_best.resolve()!=BEST.resolve():
        shutil.copy2(source_best,BEST)
    assert BEST.exists()
    self.saved_model_file=str(BEST)
    self._resume_loaders={'train':train_data,'valid':valid_data}
    # The old format has no RNG snapshot. Later recovery snapshots include all these states.
    rng=checkpoint.get('rng_state')
    if rng:
        random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
        for name,state in checkpoint.get('loader_generators',{}).items():
            loader=self._resume_loaders.get(name)
            if loader is not None:loader.generator.set_state(state)
    for k,v in checkpoint['state_dict'].items():
        assert torch.equal(self.model.state_dict()[k].cpu(),v.cpu()),k
    report={'restored_at_utc':now(),'source_checkpoint':str(SOURCE),'source_epoch':checkpoint['epoch'],
            'next_epoch':self.start_epoch,'model_tensor_equality_verified':True,'optimizer_restored':True,
            'early_stopping_cur_step':self.cur_step,'best_valid_score':self.best_valid_score,
            'original_rng_state_available':bool(rng),'rng_limitation':None if rng else
            'Legacy checkpoint has no RNG/loader state. Fixed seed 1 initialization is retained, but uninterrupted sampling cannot be reproduced.',
            'protocol_override':'User explicitly requested continuation; supplied youngmin queue restarts incomplete runs from scratch.',
            'configuration_checks':expected,'best_checkpoint_path':str(BEST)}
    write_json(BASE/'resume-restoration.json',report)
    progress.update(state='training',resume_epoch=checkpoint['epoch'],next_epoch=self.start_epoch,best_checkpoint_path=str(BEST))
    write_json(PROGRESS,dict(progress))
    print('RESUMED',json.dumps(report),flush=True)
    prior_callback=kwargs.get('callback_fn')
    def callback(epoch,score):
        if prior_callback:prior_callback(epoch,score)
        save_recovery(self,epoch,'validation_complete')
    kwargs['callback_fn']=callback
    return fit_original(self,train_data,valid_data,*args,**kwargs)

def save_recovery(self,epoch,boundary):
    obj={'config':self.config,'epoch':epoch,'cur_step':self.cur_step,
         'best_valid_score':self.best_valid_score,'best_valid_result':self.best_valid_result,
         'state_dict':self.model.state_dict(),'other_parameter':self.model.other_parameter(),
         'optimizer':self.optimizer.state_dict(),'train_loss_dict':self.train_loss_dict,
         'best_checkpoint_path':str(BEST),'boundary':boundary,
         'rng_state':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state()},
         'loader_generators':{k:v.generator.get_state() for k,v in self._resume_loaders.items() if v is not None},
         'saved_at_utc':now()}
    atomic_save(obj,LATEST)
    progress.update(last_safe_epoch=epoch,last_safe_boundary=boundary,latest_checkpoint=str(LATEST),
                    latest_checkpoint_at_utc=obj['saved_at_utc'],best_valid_score=self.best_valid_score,
                    best_checkpoint_path=str(BEST))
    write_json(PROGRESS,dict(progress))

def train_with_recovery(self,train_data,epoch_idx,*args,**kwargs):
    progress.update(state='training',current_epoch=epoch_idx,epoch_started_at_utc=now())
    write_json(PROGRESS,dict(progress))
    value=train_original(self,train_data,epoch_idx,*args,**kwargs)
    self.train_loss_dict[epoch_idx]=sum(value) if isinstance(value,tuple) else value
    progress['last_completed_training_epoch']=epoch_idx
    # Validation boundaries are saved by the fit callback, after selection/early stopping.
    if (epoch_idx+1)%self.eval_step:
        save_recovery(self,epoch_idx,'training_complete_no_validation_due')
    else:
        progress['state']='validating'
        write_json(PROGRESS,dict(progress))
    return value

def save_best_atomic(self,epoch,verbose=True,**kwargs):
    # Original RecBole state schema; atomic replacement protects the last best checkpoint.
    target=Path(kwargs.get('saved_model_file',self.saved_model_file))
    obj={'config':self.config,'epoch':epoch,'cur_step':self.cur_step,'best_valid_score':self.best_valid_score,
         'state_dict':self.model.state_dict(),'other_parameter':self.model.other_parameter(),
         'optimizer':self.optimizer.state_dict()}
    atomic_save(obj,target)
    if verbose:self.logger.info('Saving current: %s',target)

Trainer.fit=fit_resumed
Trainer._train_epoch=train_with_recovery
Trainer._save_checkpoint=save_best_atomic
threading.Thread(target=pulse,daemon=True).start()
try:
    runpy.run_path(str(CODE/'src/run_backbone.py'),run_name='__main__')
    progress.update(state='training_and_export_completed',finished_at_utc=now())
    write_json(PROGRESS,dict(progress))
except BaseException as exc:
    progress.update(state='failed',error=repr(exc),failed_at_utc=now())
    write_json(PROGRESS,dict(progress))
    raise
