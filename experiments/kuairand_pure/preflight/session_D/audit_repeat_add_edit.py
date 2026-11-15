"""Session D: audit the locked repeat_add edit. Separates natural repeat views, logging duplicates and synthetic copies.
Read-only on train_only/ and edits/; the source of every synthetic copy is re-derived from seed 1 and verified.

usage: python -I audit_repeat_add_edit.py <pure-v1 runtime dir> > repeat_add-edit-audit.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

root = Path(sys.argv[1])
tr = pd.read_csv(root / 'data/train_only/train.csv')
ed = pd.read_csv(root / 'edits/repeat_add/train_edited.csv')
base = pd.read_csv(root / 'edits/baseline/train_edited.csv')
K = int(json.load(open(root / 'edits/repeat_add/manifest.json'))['budget'])
# edited files are re-sorted by ordered(); the zero-padded suffix of event_id is the draw order
syn = ed[ed.event_id.str.startswith('synthetic:')].sort_values('event_id')
nat = ed[~ed.event_id.str.startswith('synthetic:')]
out = {'train_events_N': len(tr), 'budget_k': K, 'edited_events': len(ed), 'synthetic_events': len(syn)}
out['natural_events_unchanged'] = bool(set(nat.event_id) == set(tr.event_id) and len(nat) == len(tr))
out['baseline_equals_original_train_event_ids'] = bool(set(base.event_id) == set(tr.event_id))

# Re-derive which original row each synthetic copy was taken from (apply_methods.edit draws it first from default_rng(1)).
idx = np.random.default_rng(1).choice(len(tr), K, replace=True)
src = tr.iloc[idx].reset_index(drop=True)
cmp_cols = [c for c in tr.columns if c != 'event_id']
s = syn.reset_index(drop=True)
out['source_rederived_matches_all_columns_except_event_id'] = bool((s[cmp_cols].values == src[cmp_cols].values).all())
src_cnt = pd.Series(idx).value_counts()
out['distinct_source_events'] = int(src_cnt.size)
out['copies_per_source_histogram'] = {str(k): int(v) for k, v in src_cnt.value_counts().sort_index().items()}
out['max_copies_of_one_event'] = int(src_cnt.max())

# Classify the original (natural) pair multiplicities, then the effect of the synthetic copies.
cols = [c for c in tr.columns if c != 'event_id']
pc = tr.groupby(['user_id', 'item_id']).size()
ident = tr.duplicated(cols, keep=False)
same_t = tr.duplicated(['user_id', 'item_id', 'timestamp'], keep=False)
real_pairs = tr.groupby(['user_id', 'item_id']).timestamp.nunique()
out['natural'] = {
    'unique_pairs': int(len(pc)), 'extra_events(N-unique_pairs)': int(len(tr) - len(pc)),
    'pairs_with_2plus_events': int((pc >= 2).sum()),
    'pairs_with_real_repeat_view(distinct_timestamp>=2)': int((real_pairs >= 2).sum()),
    'extra_events_that_are_identical_rows(logging_duplicate_suspect)': int(tr.duplicated(cols).sum()),
}
srow = src.assign(_ident=ident.iloc[idx].values, _same_t=same_t.iloc[idx].values,
                  _pair_nat=pc.reindex(pd.MultiIndex.from_frame(src[['user_id', 'item_id']])).values)
out['synthetic_copies_by_source'] = {
    'source_pair_has_only_this_one_natural_event': int((srow._pair_nat == 1).sum()),
    'source_pair_already_has_2plus_natural_events': int((srow._pair_nat >= 2).sum()),
    'source_event_is_an_identical_row_duplicate_of_another_natural_event': int(srow._ident.sum()),
}
pe = ed.groupby(['user_id', 'item_id']).size()
out['after_edit'] = {
    'unique_pairs': int(len(pe)), 'unique_pairs_changed': int(len(pe) - len(pc)),
    'pairs_with_2plus_events': int((pe >= 2).sum()),
    'pairs_whose_count_increased': int((pe.reindex(pc.index) > pc).sum()),
    'max_events_per_pair': int(pe.max()),
    'pair_event_count_histogram': {str(k): int(v) for k, v in pe.value_counts().sort_index().items()},
    'events_per_user_changed_users': int((ed.groupby('user_id').size() != tr.groupby('user_id').size()).sum()),
}
out['synthetic_columns'] = {
    'timestamp_equals_source': bool((s.timestamp.values == src.timestamp.values).all()),
    'tab_equals_source': bool((s.tab.values == src.tab.values).all()),
    'is_rand_values': sorted(map(int, s.is_rand.unique())), 'labels_all_1': bool((s.label == 1).all()),
    'timestamp_range': [int(s.timestamp.min()), int(s.timestamp.max())],
    'train_timestamp_range': [int(tr.timestamp.min()), int(tr.timestamp.max())],
    'event_id_prefix': 'synthetic:repeat_add:s1:',
}
# Exposure-label hygiene: no click=0 exposure enters the edit, and all copies are original positives.
out['click0_exposures_in_edit_input'] = int((tr.label != 1).sum())
out['copies_by_tab'] = {str(k): int(v) for k, v in s.tab.value_counts().sort_index().items()}
print(json.dumps(out, indent=1, ensure_ascii=False))
