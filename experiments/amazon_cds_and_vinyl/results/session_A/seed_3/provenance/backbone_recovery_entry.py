"""Run the original backbone source, adding validation-boundary recovery only."""
from pathlib import Path
import copy
import os
import random
import runpy
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parent
CODE=ROOT/'code/method-coserec_code_only/method_coserec'
sys.path.insert(0,str(CODE/'src'))
import _compat
import numpy as np
import torch
from recbole.trainer import Trainer

FIT=Trainer.fit
SAVE=Trainer._save_checkpoint

def recoverable_fit(self,train_data,valid_data=None,*args,**kwargs):
    recovery_input=os.environ.get('CDS_MULTISEED_RECOVERY')
    if recovery_input:
        state=torch.load(recovery_input,map_location='cpu',weights_only=False)
        for key in ['model','seed','epochs','eval_step','stopping_step','valid_metric','train_batch_size','eval_batch_size','embedding_size','learning_rate','benchmark_filename']:
            assert self.config[key]==state['config'][key],key
        target_best=self.saved_model_file
        # These trusted files were produced by this experiment, not external models.
        os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
        self.resume_checkpoint(recovery_input)
        self.saved_model_file=target_best
        shutil.copyfile(state['best_checkpoint_path'],target_best)
        self.best_valid_result=state['best_valid_result']
        train_data.generator.set_state(state['train_loader_generator'])
        valid_data.generator.set_state(state['valid_loader_generator'])
        train_data._sampler.__dict__.clear()
        train_data._sampler.__dict__.update(state['train_sampler_state'])
        valid_data._sampler.__dict__.clear()
        valid_data._sampler.__dict__.update(state['valid_sampler_state'])
        random.setstate(state['rng_python'])
        np.random.set_state(state['rng_numpy'])
        torch.set_rng_state(state['rng_torch'])
        print(f'RESUME epoch={self.start_epoch}; model, optimizer, stopping, RNG, loader and sampler states restored.',flush=True)
    else:
        print(f'FRESH {self.config["model"]} seed={self.config["seed"]}; original Trainer.fit.',flush=True)
    callback=kwargs.get('callback_fn')
    def save_recovery(epoch,score):
        if callback:callback(epoch,score)
        path=Path(self.checkpoint_dir)/'recovery_latest.pth'
        temporary=path.with_suffix('.tmp')
        SAVE(self,epoch,verbose=False,saved_model_file=str(temporary))
        state=torch.load(temporary,map_location='cpu',weights_only=False)
        state.update(best_valid_result=self.best_valid_result,
                     rng_python=random.getstate(),rng_numpy=np.random.get_state(),rng_torch=torch.get_rng_state(),
                     train_loader_generator=train_data.generator.get_state(),valid_loader_generator=valid_data.generator.get_state(),
                     train_sampler_state=copy.deepcopy(train_data._sampler.__dict__),valid_sampler_state=copy.deepcopy(valid_data._sampler.__dict__),
                     best_checkpoint_path=str(self.saved_model_file),saved_at_unix=time.time())
        torch.save(state,temporary,pickle_protocol=4)
        temporary.replace(path)
        print(f'RECOVERY SAVED epoch={epoch}: {path}',flush=True)
    kwargs['callback_fn']=save_recovery
    return FIT(self,train_data,valid_data,*args,**kwargs)

Trainer.fit=recoverable_fit
runpy.run_path(str(CODE/'src/run_backbone.py'),run_name='__main__')
