"""Recovery-only adapter; executes the immutable supplied run_backbone.py."""
import json
import os
from pathlib import Path
import random
import runpy
import shutil
import sys

B = Path(__file__).resolve().parent
CODE = B / 'inputs_method-coserec_code_only/method_coserec'
sys.path.insert(0, str(CODE / 'src'))
import _compat
import numpy as np
import torch
from recbole.trainer import Trainer

source = Path(os.environ['TASK_E_RESUME_CHECKPOINT'])
original_fit = Trainer.fit
original_train = Trainer._train_epoch
original_save = Trainer._save_checkpoint

def snapshot(trainer, epoch):
    run = Path(trainer.config['checkpoint_dir']).parent
    payload = {
        'config': trainer.config, 'epoch': epoch, 'cur_step': trainer.cur_step,
        'best_valid_score': trainer.best_valid_score,
        'best_valid_result': trainer.best_valid_result,
        'state_dict': trainer.model.state_dict(),
        'other_parameter': trainer.model.other_parameter(),
        'optimizer': trainer.optimizer.state_dict(),
        'best_checkpoint': trainer.saved_model_file,
        'recovery_rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                         'torch': torch.get_rng_state()},
        'dataloader_rng': {name: loader.generator.get_state()
                           for name, loader in trainer._recovery_loaders.items()
                           if loader is not None and getattr(loader, 'generator', None) is not None},
    }
    target = run / 'last-training-state.pt'
    temporary = target.with_suffix('.writing.pt')
    torch.save(payload, temporary, pickle_protocol=4)
    temporary.replace(target)
    note = {'last_recoverable_epoch_zero_based': epoch,
            'best_valid_score': float(trainer.best_valid_score),
            'best_checkpoint': trainer.saved_model_file, 'state_file': str(target),
            'rng_saved': True, 'dataloader_rng_saved': list(payload['dataloader_rng'])}
    tmp = run / 'recovery-state.writing.json'
    tmp.write_text(json.dumps(note, indent=2)+'\n')
    tmp.replace(run / 'recovery-state.json')

def train_epoch(self, train_data, epoch_idx, *args, **kwargs):
    result = original_train(self, train_data, epoch_idx, *args, **kwargs)
    if (epoch_idx + 1) % self.eval_step:
        snapshot(self, epoch_idx)
    return result

def save_best(self, epoch, verbose=True, **kwargs):
    target = Path(self.saved_model_file)
    self.saved_model_file = str(target.with_suffix('.writing.pth'))
    try:
        original_save(self, epoch, verbose=False, **kwargs)
        Path(self.saved_model_file).replace(target)
    finally:
        self.saved_model_file = str(target)
    if verbose: self.logger.info('Saving current: %s', target)

def fit(self, train_data, valid_data=None, verbose=True, saved=True,
        show_progress=False, callback_fn=None):
    checkpoint = torch.load(source, map_location='cpu', weights_only=False)
    old = checkpoint['config']
    keys = ['model','seed','epochs','eval_step','stopping_step','valid_metric',
            'train_batch_size','eval_batch_size','embedding_size','learning_rate',
            'reg_weight','n_layers','benchmark_filename','train_neg_sample_args']
    for key in keys:
        assert old[key] == self.config[key], (key, old[key], self.config[key])
    self.model.load_state_dict(checkpoint['state_dict'])
    self.model.load_other_parameter(checkpoint.get('other_parameter'))
    self.optimizer.load_state_dict(checkpoint['optimizer'])
    self.start_epoch = int(checkpoint['epoch']) + 1
    self.cur_step = int(checkpoint['cur_step'])
    self.best_valid_score = float(checkpoint['best_valid_score'])
    self.best_valid_result = checkpoint.get('best_valid_result') or {'ndcg@20': self.best_valid_score}
    self._recovery_loaders = {'train': train_data, 'valid': valid_data}
    best_source = Path(os.environ.get('TASK_E_BEST_CHECKPOINT', str(source)))
    shutil.copy2(best_source, self.saved_model_file)
    if 'recovery_rng' in checkpoint:
        rng = checkpoint['recovery_rng']
        random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch'])
        for name, state in checkpoint.get('dataloader_rng', {}).items():
            loader = self._recovery_loaders[name]
            loader.generator.set_state(state)
    report = {'source': str(source), 'source_epoch_zero_based': int(checkpoint['epoch']),
              'start_epoch_zero_based': self.start_epoch, 'cur_step': self.cur_step,
              'best_valid_score': self.best_valid_score,
              'rng_restored': 'recovery_rng' in checkpoint,
              'settings_verified': keys, 'selected_best_checkpoint': self.saved_model_file,
              'legacy_rng_limitation': 'Source checkpoint omitted RNG state; stochastic continuation is not bitwise identical to an uninterrupted run.' if 'recovery_rng' not in checkpoint else None}
    (Path(self.config['checkpoint_dir']).parent / 'resume-runtime.json').write_text(json.dumps(report, indent=2)+'\n')
    print('RESUME '+json.dumps(report), flush=True)
    del checkpoint
    def callback(epoch, score):
        snapshot(self, epoch)
        if callback_fn: callback_fn(epoch, score)
    return original_fit(self, train_data, valid_data, verbose=verbose, saved=saved,
                        show_progress=show_progress, callback_fn=callback)

Trainer.fit = fit
Trainer._train_epoch = train_epoch
Trainer._save_checkpoint = save_best
runpy.run_path(str(CODE / 'src/run_backbone.py'), run_name='__main__')
