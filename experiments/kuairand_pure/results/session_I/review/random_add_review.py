"""Session I pre-lock review: random_add synthetic timestamps and label/future-input leakage.

Read-only with respect to the common implementation. It imports A's apply_methods.edit and
models.histories/SequenceExamples unchanged, reads the prepared runtime data, and writes one JSON.
Usage (repo root, venv active):  python experiments/kuairand_pure/results/session_I/review/random_add_review.py
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PURE = ROOT / 'experiments/kuairand_pure'
sys.path.insert(0, str(PURE))
from common import DATA, RUNTIME, read, sha          # noqa: E402
from apply_methods import edit                        # noqa: E402
from models import histories, SequenceExamples        # noqa: E402

out = {}
train = read(DATA / 'train_only/train.csv')
neg = read(DATA / 'train_only/forbidden_pairs.csv')
nitems = len(read(DATA / 'train_only/items.csv')); nusers = len(read(DATA / 'train_only/users.csv'))
edited_path = RUNTIME / 'edits/random_add/train_edited.csv'
ed = read(edited_path)
lock = json.loads((PURE / 'protocol-lock.json').read_text())

# A. budget and preservation of original events
syn = ed[ed.event_id.str.startswith('synthetic:random_add:s1:')].copy()
orig = ed[~ed.event_id.str.startswith('synthetic:')]
cols = list(train.columns)
same_orig = orig.sort_values('event_id').reset_index(drop=True)[cols].equals(train.sort_values('event_id').reset_index(drop=True)[cols])
out['budget'] = {'N_train_positive_events': len(train), 'expected_budget_floor_5pct': int(np.floor(.05 * len(train))),
                 'synthetic_rows': len(syn), 'removed_rows': len(set(train.event_id) - set(orig.event_id)),
                 'original_rows_unchanged': bool(same_orig), 'edited_rows': len(ed),
                 'edited_sha256': sha(edited_path), 'lock_edited_sha256': lock['edit_summary']['random_add']['edited_sha256']}

# B. synthetic row fields
out['synthetic_fields'] = {'label_all_1': bool(syn.label.eq(1).all()), 'tab_values': sorted(syn.tab.unique().tolist()),
                           'is_rand_values': sorted(syn.is_rand.unique().tolist()), 'event_ids_unique': bool(ed.event_id.is_unique)}

# C. timestamps stay inside each user's train span and before that user's validation period
span = train.groupby('user_id').timestamp.agg(['min', 'max'])
s = syn.join(span, on='user_id', rsuffix='_u')
valid = read(DATA / 'standard_valid.csv')
tmax_train = int(train.timestamp.max()); vmin_global = int(valid.timestamp.min())
vmin_user = valid.groupby('user_id').timestamp.min()
s['vmin'] = s.user_id.map(vmin_user)
out['timestamps'] = {
    'synthetic_range': [int(syn.timestamp.min()), int(syn.timestamp.max())],
    'baseline_train_range': [int(train.timestamp.min()), tmax_train],
    'valid_min_global': vmin_global,
    'outside_user_train_span': int(((s.timestamp < s['min']) | (s.timestamp > s['max'])).sum()),
    'after_global_train_max': int((syn.timestamp > tmax_train).sum()),
    'at_or_after_user_first_valid_event': int((s.timestamp >= s.vmin).sum()),
    'users_with_synthetic_and_valid_rows': int(s.vmin.notna().groupby(s.user_id).first().sum()),
    'synthetic_with_date_after_20220417': int((syn.date > 20220417).sum()),
    'synthetic_ts_ties_with_real_event_same_user': int(syn.merge(train[['user_id', 'timestamp']], on=['user_id', 'timestamp']).shape[0]),
    'rule': 'uniform integer ms inside the user baseline train [min,max]; drawn after the pair is accepted, independent of item and label'}

# D. pair rules: train-only forbidden set
fset = set(map(tuple, neg[['user_id', 'item_id']].to_numpy())); pset = set(map(tuple, train[['user_id', 'item_id']].to_numpy()))
sp = list(map(tuple, syn[['user_id', 'item_id']].to_numpy()))
users = set(read(DATA / 'train_only/users.csv').user_id); items = set(read(DATA / 'train_only/items.csv').item_id)
out['pairs'] = {'in_train_negative_forbidden': sum(p in fset for p in sp), 'in_train_positive': sum(p in pset for p in sp),
                'duplicate_synthetic_pairs': len(sp) - len(set(sp)), 'user_outside_eligible': sum(p[0] not in users for p in sp),
                'item_outside_vocabulary': sum(p[1] not in items for p in sp),
                'forbidden_pairs_rows': len(neg), 'forbidden_built_from': 'train_only/forbidden_pairs.csv = train-period is_click=0 exposures (prepare.py:51)'}

# E. audit-only overlap with evaluation pairs (not used for editing); compare with chance
space = len(users) * len(items) - len(fset | pset)
out['overlap_with_evaluation_audit_only'] = {}
for src in ['standard_valid', 'standard_test', 'random_test']:
    d = read(DATA / (src + '.csv'))
    allp = set(map(tuple, d[['user_id', 'item_id']].drop_duplicates().to_numpy()))
    posp = set(map(tuple, d[d.label == 1][['user_id', 'item_id']].drop_duplicates().to_numpy()))
    a, b = sum(p in allp for p in sp), sum(p in posp for p in sp)
    out['overlap_with_evaluation_audit_only'][src] = {
        'eval_unique_pairs': len(allp), 'eval_positive_pairs': len(posp), 'synthetic_in_eval_pairs': a, 'synthetic_in_eval_positive_pairs': b,
        'expected_by_chance_pairs': round(len(sp) * len(allp) / space, 2), 'expected_by_chance_positive_pairs': round(len(sp) * len(posp) / space, 2)}

# F. determinism and independence from evaluation files
re_ed, budget = edit(train.copy(), neg.copy(), nitems, 'random_add')
tmp = HERE / '.recomputed.csv'; re_ed.to_csv(tmp, index=False, lineterminator='\n')
out['determinism'] = {'edit_signature': 'edit(train, negative, nitems, method, seed)', 'recomputed_sha256': sha(tmp),
                      'matches_file': sha(tmp) == sha(edited_path), 'budget': int(budget)}
tmp.unlink()
src_text = (PURE / 'apply_methods.py').read_text()
out['determinism']['apply_methods_mentions'] = {w: (w in src_text) for w in ['standard_valid', 'standard_test', 'random_test', 'valid.csv', 'test.csv']}

# G. SASRec input does not depend on label/tab/is_rand/date, and uses train only
def arrays(frame):
    h, L = histories(frame, nusers, 50); ex = SequenceExamples(frame, 50)
    return h, L, ex.flat, ex.starts, ex.ends, ex.targets
base = arrays(ed)
rng = np.random.default_rng(7); scr = ed.copy()
scr['label'] = rng.integers(0, 2, len(scr)); scr['tab'] = rng.integers(0, 9, len(scr))
scr['is_rand'] = rng.integers(0, 2, len(scr)); scr['date'] = rng.integers(20220101, 20221231, len(scr))
alt = arrays(scr)
out['sasrec_input'] = {'identical_after_scrambling_label_tab_is_rand_date': all(np.array_equal(x, y) for x, y in zip(base, alt)),
                       'columns_read_by_history_builders': ['user_id', 'timestamp', 'event_id', 'item_id']}
hist, lengths = base[0], base[1]
synset = {}
for u, g in syn.groupby('user_id'): synset[int(u)] = set(g.item_id)
inwin = lastsyn = 0
last = ed.sort_values(['timestamp', 'event_id'], kind='stable').groupby('user_id').tail(1)
lastsyn = int(last.event_id.str.startswith('synthetic:').sum())
win = (ed.sort_values(['timestamp', 'event_id'], kind='stable').groupby('user_id').tail(50))
inwin = int(win.event_id.str.startswith('synthetic:').groupby(win.user_id).any().sum())
out['sasrec_input'].update({
    'users_with_history': int((lengths > 0).sum()), 'empty_history_users': int((lengths[1:] == 0).sum()),
    'users_with_synthetic_in_last50_eval_history': inwin, 'users_whose_last_train_event_is_synthetic': lastsyn,
    'train_prefix_examples': int(len(base[5])), 'synthetic_events_as_next_item_targets_approx': int(len(syn))})

ref = lock['inputs']['edits']['random_add/train_edited.csv']
out['verdict'] = {
    'budget_ok': out['budget']['synthetic_rows'] == out['budget']['expected_budget_floor_5pct'] and out['budget']['removed_rows'] == 0 and same_orig,
    'hash_matches_lock': out['budget']['edited_sha256'] == ref,
    'timestamps_inside_train': out['timestamps']['outside_user_train_span'] == 0 and out['timestamps']['after_global_train_max'] == 0
                               and out['timestamps']['at_or_after_user_first_valid_event'] == 0,
    'pairs_train_only_rules': out['pairs']['in_train_negative_forbidden'] == 0 and out['pairs']['in_train_positive'] == 0
                              and out['pairs']['duplicate_synthetic_pairs'] == 0 and out['pairs']['item_outside_vocabulary'] == 0,
    'deterministic_and_train_only': out['determinism']['matches_file'] and not any(out['determinism']['apply_methods_mentions'].values()),
    'sasrec_label_independent': out['sasrec_input']['identical_after_scrambling_label_tab_is_rand_date']}
out['verdict']['all_passed'] = all(out['verdict'].values())
(HERE / 'random_add_review.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n')
print(json.dumps(out, indent=2, ensure_ascii=False))
