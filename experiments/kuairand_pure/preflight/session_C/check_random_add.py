"""Independent pure-v1 audit of a random_add edited train (session C).

Rebuilds the train-only reference sets straight from the raw KuaiRand-Pure
standard log, without importing session A's code, and checks that the
synthetic positives in an edited train follow PROTOCOL.md section 4:

  * exactly floor(0.05 * N) synthetic rows, N = pre-edit eligible positive events
  * every original positive event kept unchanged (add-only)
  * synthetic users in the fixed eligible set, items in the fixed vocabulary
  * no synthetic pair is a train positive or a train known negative (is_click=0)
  * no duplicate synthetic pair
  * each synthetic timestamp inside that user's own train-positive span,
    hence inside the train dates
  * synthetic rows are not copies of valid/test events (event level)

Overlap of synthetic pairs with valid/standard_test/random_test pairs is only
counted (audit), never used as a rule: candidates must be chosen train-only.

The edited train must use raw user_id/video_id, or pass --user-map/--item-map
(CSV with columns raw,internal) to translate it back. Column names for the
edited file are configurable because session A has not published its format.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd

TRAIN = (20220408, 20220417); VALID = (20220418, 20220421)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def pairs(df, u='user_id', i='video_id'):
    return set(zip(df[u].to_numpy().tolist(), df[i].to_numpy().tolist()))


def reference(raw_dir):
    raw = Path(raw_dir)
    std = pd.read_csv(raw/'log_standard_4_08_to_4_21_pure.csv')
    std['event_id'] = 'log_standard_4_08_to_4_21_pure.csv:' + std.index.astype(str)
    tr = std[std.date.between(*TRAIN)]
    pos = tr[tr.is_click == 1]
    n_pos = pos.groupby('user_id').size()
    elig = set(n_pos[n_pos >= 2].index.tolist())
    pos = pos[pos.user_id.isin(elig)]
    vocab = set(pos.video_id.unique().tolist())
    neg = tr[(tr.is_click == 0) & tr.user_id.isin(elig) & tr.video_id.isin(vocab)]
    future = {
        'standard_valid': std[std.date.between(*VALID)],
        'standard_test': pd.read_csv(raw/'log_standard_4_22_to_5_08_pure.csv'),
        'random_test': pd.read_csv(raw/'log_random_4_22_to_5_08_pure.csv'),
    }
    return tr, pos, elig, vocab, neg, future


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', required=True, help='KuaiRand-Pure/data directory')
    ap.add_argument('--edited', required=True, help='random_add edited train CSV')
    ap.add_argument('--user-col', default='user_id'); ap.add_argument('--item-col', default='item_id')
    ap.add_argument('--time-col', default='timestamp')
    ap.add_argument('--user-map'); ap.add_argument('--item-map')
    ap.add_argument('--budget-frac', type=float, default=0.05)
    ap.add_argument('--out', help='write the JSON report here')
    a = ap.parse_args()

    tr, pos, elig, vocab, neg, future = reference(a.raw)
    N = len(pos); budget = int(np.floor(a.budget_frac * N))
    ed = pd.read_csv(a.edited)
    ed = ed.rename(columns={a.user_col: 'user_id', a.item_col: 'video_id', a.time_col: 'time_ms'})
    for col, m in (('user_id', a.user_map), ('video_id', a.item_map)):
        if m:
            mp = pd.read_csv(m)
            raw_c, int_c = ('raw', 'internal') if 'raw' in mp.columns else (mp.columns[0], mp.columns[1])
            ed[col] = ed[col].map(dict(zip(mp[int_c], mp[raw_c])))
            if ed[col].isna().any():
                sys.exit(f'{col}: ids missing from map')

    # Original positives must survive as a multiset; the rest is synthetic.
    key = ['user_id', 'video_id', 'time_ms']
    orig = pos[key].astype('int64'); edk = ed[key].astype('int64')
    oc = orig.value_counts(); ec = edk.value_counts()
    missing = (oc - ec.reindex(oc.index).fillna(0)).clip(lower=0).sum()
    extra = (ec - oc.reindex(ec.index).fillna(0)).clip(lower=0)
    syn = extra[extra > 0].reset_index().loc[lambda d: d.index.repeat(d['count'])][key].reset_index(drop=True)

    pos_p, neg_p = pairs(pos), pairs(neg)
    syn_p = list(zip(syn.user_id.tolist(), syn.video_id.tolist()))
    span = pos.groupby('user_id').time_ms.agg(['min', 'max'])
    lo = span['min'].reindex(syn.user_id).to_numpy(); hi = span['max'].reindex(syn.user_id).to_numpy()
    t = syn.time_ms.to_numpy()
    fut_events = {k: set(zip(v.user_id, v.video_id, v.time_ms)) for k, v in future.items()}
    syn_e = set(zip(syn.user_id, syn.video_id, syn.time_ms))

    checks = {
        'original_positive_events_missing': int(missing),
        'synthetic_rows': len(syn), 'budget_floor_0.05N': budget,
        'budget_met_exactly': len(syn) == budget,
        'synthetic_user_not_eligible': int(sum(u not in elig for u, _ in syn_p)),
        'synthetic_item_not_in_vocab': int(sum(i not in vocab for _, i in syn_p)),
        'synthetic_pair_is_train_positive': int(sum(p in pos_p for p in syn_p)),
        'synthetic_pair_is_train_known_negative': int(sum(p in neg_p for p in syn_p)),
        'duplicate_synthetic_pairs': len(syn_p) - len(set(syn_p)),
        'timestamp_outside_user_train_span': int(((t < lo) | (t > hi)).sum()),
        'timestamp_range_ms': [int(t.min()), int(t.max())] if len(t) else None,
        'train_positive_time_range_ms': [int(pos.time_ms.min()), int(pos.time_ms.max())],
        'synthetic_rows_copying_future_events': {k: len(syn_e & v) for k, v in fut_events.items()},
    }
    hard = ['original_positive_events_missing', 'synthetic_user_not_eligible', 'synthetic_item_not_in_vocab',
            'synthetic_pair_is_train_positive', 'synthetic_pair_is_train_known_negative',
            'duplicate_synthetic_pairs', 'timestamp_outside_user_train_span']
    ok = checks['budget_met_exactly'] and all(checks[k] == 0 for k in hard) \
        and all(v == 0 for v in checks['synthetic_rows_copying_future_events'].values())
    report = {
        'protocol': 'pure-v1', 'check': 'random_add synthetic positives (session C)', 'pass': bool(ok),
        'inputs': {'edited_train': a.edited, 'edited_train_sha256': sha256(a.edited),
                   **{f'raw/{p.name}': sha256(p) for p in sorted(Path(a.raw).glob('log_*.csv'))}},
        'reference': {'N_eligible_positive_events': N, 'eligible_users': len(elig), 'vocab_items': len(vocab),
                      'unique_positive_pairs': len(pos_p), 'known_negative_pairs': len(neg_p),
                      'pairs_with_both_labels': len(pos_p & neg_p)},
        'checks': checks,
        'audit_only_overlap_with_future_pairs': {k: len(set(syn_p) & pairs(v)) for k, v in future.items()},
    }
    text = json.dumps(report, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text + '\n')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
