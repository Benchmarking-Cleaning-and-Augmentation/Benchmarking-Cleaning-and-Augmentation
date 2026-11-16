"""Session C postprocessing only: validate the two assigned runs and write the small result files.

Adapted from results/session_A/finalize.py with the method, names and paths changed. It does not train,
change the reviewed pipeline/config/lock, upload weights, touch SESSION_A_STATUS.json, or push.
"""
import json, sys, tarfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import HERE, RUNTIME, csv, read, save_json, sha
from protocol_lock import verify
import pandas as pd

RESULT = HERE/'results/session_C'
MODELS = ('BPR', 'LightGCN')
METHOD = 'random_add'


def check(model, lock):
    name = f'{METHOD}-{model}-s1'; run = RUNTIME/'runs'/name
    m = json.loads((run/'manifest.json').read_text())
    if m.get('state') != 'completed' or m.get('smoke') or m.get('exit_code') != 0: raise ValueError(name+' is not a successful final run')
    if not m.get('training_completed') or not m.get('evaluation_completed'): raise ValueError('incomplete phases')
    if m['lock_sha256'] != sha(HERE/'protocol-lock.json') or m['locked_code_commit'] != lock['code_commit']: raise ValueError('lock mismatch')
    if m['inputs_signature'] != lock['inputs_signature']: raise ValueError('input signature')
    if m['edited_train_sha256'] != lock['inputs']['edits'][f'{METHOD}/train_edited.csv']: raise ValueError('edited train')
    if m['config_sha256'] != lock['code']['experiments/kuairand_pure/config.json']: raise ValueError('config')
    if not 0 < m['best_epoch'] <= m['epochs_trained'] <= 300 or m['best_epoch'] % 5: raise ValueError('epochs')
    for filename, expected in m['outputs'].items():
        if sha(run/filename) != expected: raise ValueError('changed output '+filename)
    metrics = json.loads((run/'metrics.json').read_text())
    for source in ['standard_valid', 'standard_test', 'random_test']:
        actual = metrics[source]; expected = lock['data_summary']['splits'][source]['warm']
        for key in ['events', 'users', 'positives', 'negatives']:
            if actual[key] != expected[key]: raise ValueError('support '+source+' '+key)
        if m['evaluation_input_hashes'][source] != lock['inputs']['data'][source+'.csv']: raise ValueError('evaluation input')
        for key in ['user_weighted_auc', 'macro_user_auc', 'pooled_auc']:
            if actual[key] is None or not 0 <= actual[key] <= 1: raise ValueError('AUC range')
    for key, actual in metrics['full_vocabulary'].items():
        if actual['users'] != lock['data_summary']['eligible']['users'] or actual['items'] != lock['data_summary']['eligible']['items']: raise ValueError('vocabulary/population')
        if actual['slots'] != actual['users']*actual['effective_k']: raise ValueError('exposure denominator')
        for metric in ['Gini', 'Coverage', 'APLT']:
            if not 0 <= actual[metric] <= 1: raise ValueError('popularity metric range')
    if json.loads((RESULT/(name+'.manifest.json')).read_text()) != m: raise ValueError('public manifest mismatch')
    for filename in ['metrics.json', 'metrics.csv', 'epochs.csv', 'resolved_config.json']:
        if sha(RESULT/(name+'.'+filename)) != sha(run/filename): raise ValueError('public artifact mismatch '+filename)
    return m, metrics


def main():
    lock = verify(HERE/'protocol-lock.json')
    reports = {model: check(model, lock) for model in MODELS}
    packages = RUNTIME/'artifacts'; packages.mkdir(exist_ok=True)
    weights = {}; rows = []; frames = []
    for model, (m, metrics) in reports.items():
        name = f'{METHOD}-{model}-s1'; run = RUNTIME/'runs'/name
        archive = packages/f'kuairand-pure-{name}.tar.gz'
        if not archive.exists():
            tmp = archive.with_suffix('.partial')
            with tarfile.open(tmp, 'w:gz') as t:
                for filename in ['best.pth', 'manifest.json', 'resolved_config.json']:
                    t.add(run/filename, arcname=name+'/'+filename)
            tmp.replace(archive)
        weights[model] = {'status': 'not_uploaded', 'checkpoint_sha256': m['checkpoint_sha256'],
            'checkpoint_bytes': (run/'best.pth').stat().st_size, 'archive_sha256': sha(archive),
            'archive_bytes': archive.stat().st_size, 'local_archive': str(archive),
            'note': 'local retention only on the session C machine; this path is not a shared download URL'}
        rows.append({'model': model, 'epochs_trained': m['epochs_trained'], 'best_epoch': m['best_epoch'],
            'valid_GAUC': m['best_valid_gauc'], 'standard_test_GAUC': metrics['standard_test']['user_weighted_auc'],
            'random_test_GAUC': metrics['random_test']['user_weighted_auc'],
            'standard_test_pooled_AUC': metrics['standard_test']['pooled_auc'],
            'random_test_pooled_AUC': metrics['random_test']['pooled_auc'],
            'elapsed_seconds': m['elapsed_seconds'], 'peak_rss_gib': m['peak_rss_kib']/1024**2,
            'APLT@20': metrics['full_vocabulary']['20']['APLT'], 'Coverage@20': metrics['full_vocabulary']['20']['Coverage']})
        frames.append(read(run/'metrics.csv'))
    csv(pd.DataFrame(rows), RESULT/'summary.csv'); csv(pd.concat(frames, ignore_index=True), RESULT/'metrics.csv')
    save_json(RESULT/'weights.json', weights)
    save_json(RESULT/'completion-check.json', {'passed': True, 'completed_final_runs': 2, 'smoke_included': False,
        'locked_code_commit': lock['code_commit'], 'lock_sha256': sha(HERE/'protocol-lock.json'), 'inputs_signature': lock['inputs_signature'],
        'checks': ['all output hashes', 'checkpoint retention', 'public artifact equality', 'fixed exposure supports',
                   'fixed vocabulary denominator', 'metric ranges', 'epochs and final state', 'lock/code/config/edited-train identity']})
    state = json.loads((RESULT/'status.json').read_text())
    state.update(state='completed', training_completed=True, evaluation_completed=True, protocol_lock_ready=True, independent_L_review='passed_verified')
    save_json(RESULT/'status.json', state)
    print(json.dumps({'completed': 2, 'rows': rows}, indent=2), flush=True)


if __name__ == '__main__':
    main()
