"""Resume via a small adapter; execute the supplied run_backbone.py unchanged."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import runpy
import shutil
import sys

ROOT = Path(os.environ['H_SEED_ROOT'])
CODE = Path('/workspace/experiment_h/inputs/method-coserec_code_only/method_coserec')
sys.path.insert(0, str(CODE / 'src'))
import _compat
import numpy as np
import torch
from recbole.trainer import Trainer

SOURCE = Path(os.environ.get('H_RESUME_CHECKPOINT', '/nonexistent'))
CHECKPOINTS = Path(os.environ['H_SEED_RUN']) / 'recbole_ckpt'
BEST = CHECKPOINTS / 'best.pth'
LATEST = CHECKPOINTS / 'latest-resume.pth'
PROGRESS = ROOT / 'resume-progress.json'
fit_original = Trainer.fit
train_epoch_original = Trainer._train_epoch

def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)

def snapshot(trainer, train_data, valid_data, epoch):
    payload = {
        'config': trainer.config, 'epoch': epoch, 'cur_step': trainer.cur_step,
        'best_valid_score': trainer.best_valid_score,
        'best_valid_result': trainer.best_valid_result,
        'state_dict': trainer.model.state_dict(),
        'other_parameter': trainer.model.other_parameter(),
        'optimizer': trainer.optimizer.state_dict(),
        'rng_python': random.getstate(), 'rng_numpy': np.random.get_state(),
        'rng_torch': torch.get_rng_state(),
        'loader_rng_train': train_data.generator.get_state(),
        'loader_rng_valid': valid_data.generator.get_state(),
        'best_checkpoint': str(BEST),
    }
    tmp = LATEST.with_suffix('.tmp')
    torch.save(payload, tmp, pickle_protocol=4)
    tmp.replace(LATEST)
    atomic_json(PROGRESS, {'last_completed_epoch': epoch, 'next_epoch': epoch + 1,
                          'cur_step': trainer.cur_step, 'best_valid_score': trainer.best_valid_score,
                          'latest_checkpoint': str(LATEST), 'best_checkpoint': str(BEST),
                          'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          'rng_states_saved': True})
    print(f'RESUME_SNAPSHOT epoch={epoch} next_epoch={epoch+1} cur_step={trainer.cur_step}', flush=True)

def resumed_fit(self, train_data, valid_data=None, verbose=True, saved=True,
                show_progress=False, callback_fn=None):
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    if SOURCE.exists():
        checkpoint = torch.load(SOURCE, map_location=self.device, weights_only=False)
        keys = ['model', 'seed', 'epochs', 'train_batch_size', 'eval_batch_size', 'learning_rate',
                'eval_step', 'stopping_step', 'valid_metric', 'MAX_ITEM_LIST_LENGTH',
                'hidden_size', 'inner_size', 'n_layers', 'n_heads', 'loss_type']
        for key in keys:
            assert checkpoint['config'][key] == self.config[key], f'Config mismatch: {key}'
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.load_other_parameter(checkpoint.get('other_parameter'))
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.start_epoch = int(checkpoint['epoch']) + 1
        self.cur_step = int(checkpoint['cur_step'])
        self.best_valid_score = float(checkpoint['best_valid_score'])
        self.best_valid_result = checkpoint.get('best_valid_result') or {'ndcg@20': self.best_valid_score}
        CHECKPOINTS.mkdir(parents=True, exist_ok=True)
        if 'best_checkpoint' in checkpoint:
            assert BEST.exists(), 'A latest checkpoint also requires its associated best checkpoint'
        elif SOURCE.resolve() != BEST.resolve():
            shutil.copy2(SOURCE, BEST)
        self.saved_model_file = str(BEST)
        has_rng = 'rng_torch' in checkpoint
        if has_rng:
            random.setstate(checkpoint['rng_python'])
            np.random.set_state(checkpoint['rng_numpy'])
            torch.set_rng_state(checkpoint['rng_torch'])
            train_data.generator.set_state(checkpoint['loader_rng_train'])
            valid_data.generator.set_state(checkpoint['loader_rng_valid'])
        atomic_json(ROOT / 'resume-restoration.json', {
            'source': str(SOURCE), 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            'checkpoint_epoch': checkpoint['epoch'], 'next_epoch': self.start_epoch,
            'model_restored': True, 'optimizer_restored': True, 'cur_step': self.cur_step,
            'best_valid_score': self.best_valid_score, 'rng_restored': has_rng,
            'rng_limitation': None if has_rng else 'Original checkpoint lacks RNG state. Seed remains 1; this is not a bitwise continuation.',
            'fixed_source_sha256': hashlib.sha256((CODE / 'src/run_backbone.py').read_bytes()).hexdigest(),
        })
        print(f'RESUMED checkpoint_epoch={checkpoint["epoch"]} next_epoch={self.start_epoch} '
              f'best_valid_score={self.best_valid_score} cur_step={self.cur_step} rng_restored={has_rng}', flush=True)
    else:
        self.saved_model_file = str(BEST)
        print('FRESH_FIT: seed-specific model initialization; per-epoch recovery snapshots enabled', flush=True)
    # These closures save non-validation epochs after training, and validation
    # epochs only after RecBole updates the early-stopping counters and best model.
    def train_one(trainer, data, epoch_idx, *args, **kwargs):
        loss = train_epoch_original(trainer, data, epoch_idx, *args, **kwargs)
        if (epoch_idx + 1) % trainer.eval_step:
            snapshot(trainer, train_data, valid_data, epoch_idx)
        return loss
    def validated(epoch_idx, score):
        snapshot(self, train_data, valid_data, epoch_idx)
        if callback_fn:
            callback_fn(epoch_idx, score)
    Trainer._train_epoch = train_one
    try:
        return fit_original(self, train_data, valid_data, verbose=verbose, saved=saved,
                            show_progress=show_progress, callback_fn=validated)
    finally:
        Trainer._train_epoch = train_epoch_original

if __name__ == '__main__':
    Trainer.fit = resumed_fit
    sys.argv[0] = str(CODE / 'src/run_backbone.py')
    runpy.run_path(str(CODE / 'src/run_backbone.py'), run_name='__main__')
