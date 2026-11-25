"""Run the unchanged shared backbone script with atomic recovery and RNG snapshots."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import random
import runpy
import sys
import threading
import time

parser=argparse.ArgumentParser(add_help=False)
parser.add_argument('--run',required=True);parser.add_argument('--seed',type=int,required=True)
parser.add_argument('--backbone',required=True)
args,_=parser.parse_known_args()
RUN=Path(args.run);RECOVERY=RUN/'recovery';RECOVERY.mkdir(exist_ok=True)
CODE=Path('/workspace/cds_random_add_C/code/method_coserec')
sys.path.insert(0,str(CODE/'src'))
import _compat
import numpy as np
import torch
from recbole.trainer import Trainer

BEST=RECOVERY/'best.pth';LATEST=RECOVERY/'latest.pth'
PROGRESS=RUN/'progress.json';LOCK=threading.RLock()
progress={'pid':os.getpid(),'seed':args.seed,'backbone':args.backbone,'state':'initializing'}

def now():return dt.datetime.now(dt.timezone.utc).isoformat()

def write_json(p,obj):
    with LOCK:
        tmp=p.with_name(f'{p.name}.{threading.get_ident()}.tmp')
        tmp.write_text(json.dumps(obj,indent=2,default=str)+'\n');tmp.replace(p)

def atomic_torch_save(obj,p):
    tmp=p.with_name(p.name+'.tmp')
    with tmp.open('wb') as f:
        torch.save(obj,f,pickle_protocol=4);f.flush();os.fsync(f.fileno())
    tmp.replace(p)

def pulse():
    while True:
        with LOCK:
            progress['heartbeat_at_utc']=now()
            try:progress['rss_kib']=int(next(x for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('VmRSS:')).split()[1])
            except (OSError,StopIteration):pass
            write_json(PROGRESS,dict(progress))
        time.sleep(30)

fit_original=Trainer.fit
train_original=Trainer._train_epoch

def save_recovery(self,epoch,boundary):
    rng={'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state()}
    state={'config':self.config,'epoch':epoch,'state_dict':self.model.state_dict(),
           'other_parameter':self.model.other_parameter(),'optimizer':self.optimizer.state_dict(),
           'cur_step':self.cur_step,'best_valid_score':self.best_valid_score,
           'best_valid_result':self.best_valid_result,'train_loss_dict':self.train_loss_dict,
           'best_checkpoint_path':str(BEST) if BEST.exists() else None,
           'rng_state':rng,'loader_generators':{k:v.generator.get_state() for k,v in self._loaders.items() if v is not None},
           'boundary':boundary,'saved_at_utc':now()}
    atomic_torch_save(state,LATEST)
    with LOCK:
        progress.update(last_safe_epoch=epoch,last_safe_boundary=boundary,
                        latest_checkpoint=str(LATEST),latest_checkpoint_at_utc=state['saved_at_utc'],
                        best_valid_score=self.best_valid_score,best_checkpoint_path=str(BEST))
        write_json(PROGRESS,dict(progress))

def fit_with_recovery(self,train_data,valid_data=None,*fit_args,**kwargs):
    expected={'model':args.backbone,'seed':args.seed,'epochs':300,'eval_step':5,'stopping_step':4,
              'train_batch_size':2048,'eval_batch_size':4096,'embedding_size':64,
              'valid_metric':'NDCG@20','benchmark_filename':['train','valid','test']}
    if args.backbone=='LightGCN':expected['n_layers']=2
    for key,value in expected.items():assert self.config[key]==value,(key,self.config[key],value)
    assert str(self.config['device'])=='cpu'
    write_json(RUN/'effective-config.json',{k:str(v) if isinstance(v,torch.device) else v
               for k,v in self.config.final_config_dict.items()})
    self._loaders={'train':train_data,'valid':valid_data}
    self.saved_model_file=str(BEST)
    checkpoint_path=os.environ.get('CDS_ADDITIONAL_RESUME')
    if checkpoint_path:
        checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        for key,value in expected.items():assert checkpoint['config'][key]==value,key
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.load_other_parameter(checkpoint.get('other_parameter'))
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.start_epoch=int(checkpoint['epoch'])+1;self.cur_step=int(checkpoint['cur_step'])
        self.best_valid_score=checkpoint['best_valid_score'];self.best_valid_result=checkpoint['best_valid_result']
        self.train_loss_dict=checkpoint.get('train_loss_dict',{})
        assert checkpoint.get('best_checkpoint_path') is None or Path(checkpoint['best_checkpoint_path'])==BEST
        if checkpoint.get('best_checkpoint_path'):assert BEST.exists()
        rng=checkpoint['rng_state']
        random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
        for name,state in checkpoint['loader_generators'].items():
            loader=self._loaders.get(name)
            if loader is not None:loader.generator.set_state(state)
        write_json(RUN/'restoration.json',{'at_utc':now(),'checkpoint':checkpoint_path,
                   'source_epoch':checkpoint['epoch'],'next_epoch':self.start_epoch,
                   'model_optimizer_early_stopping_and_rng_restored':True})
        print(f'RESUME epoch {checkpoint["epoch"]} -> {self.start_epoch}, RNG/optimizer/early stopping restored',flush=True)
    else:
        assert self.start_epoch==0
        print(f'FRESH seed={args.seed} backbone={args.backbone} epoch=0; original training settings',flush=True)
    prior_callback=kwargs.get('callback_fn')
    def callback(epoch,score):
        if prior_callback:prior_callback(epoch,score)
        save_recovery(self,epoch,'validation_complete')
    kwargs['callback_fn']=callback
    return fit_original(self,train_data,valid_data,*fit_args,**kwargs)

def train_with_recovery(self,train_data,epoch_idx,*a,**kw):
    with LOCK:
        progress.update(state='training',current_epoch=epoch_idx,epoch_started_at_utc=now())
        write_json(PROGRESS,dict(progress))
    value=train_original(self,train_data,epoch_idx,*a,**kw)
    self.train_loss_dict[epoch_idx]=sum(value) if isinstance(value,tuple) else value
    with LOCK:progress['last_completed_training_epoch']=epoch_idx
    if (epoch_idx+1)%self.eval_step:save_recovery(self,epoch_idx,'training_complete_no_validation_due')
    else:
        with LOCK:
            progress['state']='validating';write_json(PROGRESS,dict(progress))
    return value

def save_best_atomic(self,epoch,verbose=True,**kwargs):
    p=Path(kwargs.get('saved_model_file',self.saved_model_file))
    state={'config':self.config,'epoch':epoch,'cur_step':self.cur_step,
           'best_valid_score':self.best_valid_score,'state_dict':self.model.state_dict(),
           'other_parameter':self.model.other_parameter(),'optimizer':self.optimizer.state_dict()}
    atomic_torch_save(state,p)
    if verbose:self.logger.info('Saving current: %s',p)

Trainer.fit=fit_with_recovery;Trainer._train_epoch=train_with_recovery;Trainer._save_checkpoint=save_best_atomic
threading.Thread(target=pulse,daemon=True).start()
try:
    runpy.run_path(str(CODE/'src/run_backbone.py'),run_name='__main__')
    with LOCK:
        progress.update(state='training_and_export_completed',finished_at_utc=now());write_json(PROGRESS,dict(progress))
except BaseException as exc:
    with LOCK:
        progress.update(state='failed',error=repr(exc),failed_at_utc=now());write_json(PROGRESS,dict(progress))
    raise
