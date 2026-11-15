"""Session F read-only audit of the shared CoSeRec (insert-only) edit. No training, no new split.

Run from the repository root after the common `prepare.py` and `apply_methods.py`:
    python experiments/kuairand_pure/preflight/session_F/coserec_edit_check.py --out <json>

It reads only runtime outputs under runs/kuairand_pure/pure-v1 and writes one JSON file. The overlap with the
valid/test files is counted for audit only; it is never used to filter or change the edit (PROTOCOL section 4).
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / 'runs/kuairand_pure/pure-v1'
LOCK = ROOT / 'experiments/kuairand_pure/protocol-lock.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pairs(df):
    return set(zip(df.user_id, df.item_id))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    out = ap.parse_args().out
    lock = json.loads(LOCK.read_text())
    base = pd.read_csv(RUN / 'edits/baseline/train_edited.csv')
    ed = pd.read_csv(RUN / 'edits/coserec/train_edited.csv')
    manifest = json.loads((RUN / 'edits/coserec/manifest.json').read_text())
    forb = pd.read_csv(RUN / 'data/train_only/forbidden_pairs.csv')
    users = pd.read_csv(RUN / 'data/train_only/users.csv')
    items = pd.read_csv(RUN / 'data/train_only/items.csv')

    base_ids, ed_ids = set(base.event_id), set(ed.event_id)
    added = ed[~ed.event_id.isin(base_ids)]
    removed = base_ids - ed_ids
    merged = base.merge(ed, on='event_id', suffixes=('_b', '_e'))
    cols = ['user_id', 'item_id', 'timestamp', 'label', 'date', 'tab', 'is_rand', 'rating']
    originals_identical = len(merged) == len(base) and all((merged[c + '_b'] == merged[c + '_e']).all() for c in cols)

    added_pairs = list(zip(added.user_id, added.item_id))
    base_pairs, forb_pairs = pairs(base), pairs(forb)
    span = base.groupby('user_id').timestamp.agg(['min', 'max']).loc[added.user_id]
    in_span = (added.timestamp.values >= span['min'].values - 1) & (added.timestamp.values <= span['max'].values)
    budget = int(np.floor(0.05 * len(base)))
    hist = base.groupby('user_id').size()
    per_user = added.groupby('user_id').size().reindex(hist.index).fillna(0)

    audit_only = {}
    for name in ['standard_valid', 'standard_test', 'random_test']:
        d = pd.read_csv(RUN / f'data/{name}.csv', usecols=['user_id', 'item_id'])
        audit_only[name] = len(set(added_pairs) & pairs(d))

    result = {
        'checked_by_session': 'F',
        'edited_train_sha256': sha(RUN / 'edits/coserec/train_edited.csv'),
        'lock_edited_train_sha256': lock['edit_summary']['coserec']['edited_sha256'],
        'edited_train_hash_matches_lock': sha(RUN / 'edits/coserec/train_edited.csv') == lock['edit_summary']['coserec']['edited_sha256'],
        'manifest_operator': manifest['operator'],
        'manifest_coserec': manifest['coserec'],
        'manifest_future_inputs_read': manifest['future_inputs_read'],
        'baseline_events_N': int(len(base)),
        'budget_floor_5pct_N': budget,
        'manifest_budget': manifest['budget'],
        'added_events': int(len(added)),
        'removed_events': int(len(removed)),
        'added_equals_budget': int(len(added)) == budget == manifest['budget'],
        'edited_events': int(len(ed)),
        'event_ids_unique': bool(ed.event_id.is_unique),
        'original_rows_byte_identical_in_edit': bool(originals_identical),
        'added_label_values': sorted(added.label.unique().tolist()),
        'added_event_id_prefix': sorted({e.rsplit(':', 1)[0] for e in added.event_id}),
        'added_unique_pairs': len(set(added_pairs)),
        'added_pairs_already_baseline_positive': int(sum(p in base_pairs for p in added_pairs)),
        'added_pairs_known_train_negative': int(sum(p in forb_pairs for p in added_pairs)),
        'added_users_outside_eligible': int((~added.user_id.isin(set(users.user_id))).sum()),
        'added_items_outside_vocabulary': int((~added.item_id.isin(set(items.item_id))).sum()),
        'eligible_users': int(len(users)),
        'vocabulary_items': int(len(items)),
        'added_timestamps_inside_user_train_span': int(in_span.sum()),
        'added_date_range': [int(added.date.min()), int(added.date.max())],
        'users_receiving_inserts': int(added.user_id.nunique()),
        'max_inserts_per_user': int(added.groupby('user_id').size().max()),
        'corr_inserts_vs_history_length': round(float(np.corrcoef(per_user, hist)[0, 1]), 4),
        'distinct_inserted_items': int(added.item_id.nunique()),
        'empty_history_users_after_edit': int(manifest['empty_history_users']),
        'audit_only_added_pairs_also_present_in_evaluation_files': audit_only,
        'audit_only_note': 'Counted after the edit was fixed. Not used to filter candidates or change labels.',
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
