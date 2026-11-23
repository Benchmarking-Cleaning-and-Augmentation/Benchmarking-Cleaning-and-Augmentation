"""Restore training state, then execute the unchanged supplied run_backbone.py.
The first supplied checkpoint has no RNG state. That limitation is recorded.
New per-epoch snapshots include RNG and dataloader generator states.
"""
import os,sys,json,random,runpy,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'inputs/method-coserec_code_only/method_coserec'
sys.path.insert(0,str(CODE/'src'))
import _compat
import numpy as np
import torch
from recbole.trainer import Trainer

SOURCE=Path(os.environ['L_RESUME_SOURCE'])
BEST=Path(os.environ['L_RESUME_BEST'])
LATEST=Path(os.environ['L_RESUME_LATEST'])
PROVENANCE=Path(os.environ['L_RESUME_PROVENANCE'])
EXPECTED={'epochs':300,'eval_step':5,'stopping_step':4,'train_batch_size':2048,'eval_batch_size':4096,'seed':1,'valid_metric':'NDCG@20','MAX_ITEM_LIST_LENGTH':50,'model':'SASRec'}
original_fit=Trainer.fit

def write_checkpoint(trainer,train_data,valid_data,epoch):
    state={'config':trainer.config,'epoch':epoch,'cur_step':trainer.cur_step,
        'best_valid_score':trainer.best_valid_score,'best_valid_result':trainer.best_valid_result,
        'state_dict':trainer.model.state_dict(),'other_parameter':trainer.model.other_parameter(),
        'optimizer':trainer.optimizer.state_dict(),
        'resume_rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'train_generator':train_data.generator.get_state(),
            'valid_generator':valid_data.generator.get_state() if hasattr(valid_data,'generator') else None},
        'resume_best_checkpoint':str(BEST),'saved_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    tmp=LATEST.with_suffix('.tmp.pth');torch.save(state,tmp,pickle_protocol=4);tmp.replace(LATEST)
    print(f'RESUME SNAPSHOT saved after epoch {epoch}: {LATEST}',flush=True)

def resumed_fit(self,train_data,valid_data=None,*args,**kwargs):
    checkpoint=torch.load(SOURCE,map_location='cpu',weights_only=False)
    for key,value in EXPECTED.items():
        assert checkpoint['config'][key]==value,(key,checkpoint['config'][key],value)
        assert self.config[key]==value,(key,self.config[key],value)
    # Standard RecBole restoration, with explicit weights_only=False via the
    # PyTorch environment setting for this locally generated trusted checkpoint.
    self.resume_checkpoint(SOURCE)
    self.saved_model_file=str(BEST)
    self.best_valid_result=checkpoint.get('best_valid_result') or {'ndcg@20':float(self.best_valid_score)}
    rng=checkpoint.get('resume_rng')
    if rng:
        random.setstate(rng['python']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch'])
        train_data.generator.set_state(rng['train_generator'])
        if rng.get('valid_generator') is not None:valid_data.generator.set_state(rng['valid_generator'])
    info={'source_checkpoint':str(SOURCE),'source_sha256':hashlib.file_digest(SOURCE.open('rb'),'sha256').hexdigest(),
        'checkpoint_epoch_zero_based':checkpoint['epoch'],'resume_epoch_zero_based':self.start_epoch,
        'restored_model':True,'restored_optimizer':True,'restored_early_stopping':True,
        'rng_restored':bool(rng),'rng_limitation':None if rng else 'Original checkpoint has no RNG state. Seed remains 1; this resumed trajectory is not bit-identical to uninterrupted training.',
        'best_valid_score_restored':float(self.best_valid_score),'best_checkpoint':str(BEST),
        'fixed_runner_sha256':hashlib.file_digest((CODE/'src/run_backbone.py').open('rb'),'sha256').hexdigest(),
        'settings_verified':EXPECTED,'restored_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    PROVENANCE.write_text(json.dumps(info,indent=2));print('RESUME CONFIRMED '+json.dumps(info),flush=True)
    del checkpoint
    callback=kwargs.get('callback_fn')
    def save_boundary(epoch,score):
        if callback:callback(epoch,score)
        write_checkpoint(self,train_data,valid_data,epoch)
    kwargs['callback_fn']=save_boundary
    original_train_epoch=self._train_epoch
    def train_epoch_with_snapshot(data,epoch_idx,*epoch_args,**epoch_kwargs):
        result=original_train_epoch(data,epoch_idx,*epoch_args,**epoch_kwargs)
        # Validation epochs are saved by callback after validation updates
        # best score and early stopping. Other epochs need no validation.
        if self.eval_step > 0 and valid_data and (epoch_idx+1)%self.eval_step != 0:
            write_checkpoint(self,train_data,valid_data,epoch_idx)
        return result
    self._train_epoch=train_epoch_with_snapshot
    return original_fit(self,train_data,valid_data,*args,**kwargs)

Trainer.fit=resumed_fit
runpy.run_path(str(CODE/'src/run_backbone.py'),run_name='__main__')
