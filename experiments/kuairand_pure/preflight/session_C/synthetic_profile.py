"""Describe where random_add puts its synthetic positives (descriptive only, no edits)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(sys.argv[1])  # runs/kuairand_pure/pure-v1
ed = pd.read_csv(R/'edits/random_add/train_edited.csv')
base = pd.read_csv(R/'edits/baseline/train_edited.csv')
syn = ed[ed.event_id.str.startswith('synthetic:')]
pop = base.groupby('item_id').size()                       # pre-edit positive event frequency
head = set(pop.sort_values(ascending=False, kind='stable').index[:int(np.ceil(0.2*len(pop)))])
per_user = syn.groupby('user_id').size(); n_users = base.user_id.nunique()
hist = base.groupby('user_id').size()
span_ms = (base.groupby('user_id').timestamp.max() - base.groupby('user_id').timestamp.min())
out = {
 'synthetic_rows': len(syn), 'pre_edit_events': len(base), 'post_edit_events': len(ed),
 'users_total': int(n_users), 'users_with_synthetic': int(per_user.size),
 'synthetic_per_touched_user': {'mean': round(float(per_user.mean()), 3), 'max': int(per_user.max()), 'p99': int(per_user.quantile(.99))},
 'synthetic_share_on_head_items': round(float(syn.item_id.isin(head).mean()), 4),
 'head_items_share_of_pre_edit_events': round(float(base.item_id.isin(head).mean()), 4),
 'items_receiving_synthetic': int(syn.item_id.nunique()), 'vocab_items': int(pop.size),
 'median_pre_edit_count_of_synthetic_items': float(pop.reindex(syn.item_id).median()),
 'median_pre_edit_count_of_real_events_items': float(pop.reindex(base.item_id).median()),
 'max_synthetic_added_to_one_item': int(syn.groupby('item_id').size().max()),
 'synthetic_tab_values': sorted(syn.tab.unique().tolist()), 'synthetic_label_values': sorted(syn.label.unique().tolist()),
 'users_whose_history_grows_over_10pct': int(((per_user/hist.reindex(per_user.index)) > 0.10).sum()),
 'users_with_zero_time_span_but_synthetic': int((span_ms.reindex(per_user.index) == 0).sum()),
 'synthetic_date_min_max': [int(syn.date.min()), int(syn.date.max())],
 'timestamp_ties_after_edit': int(ed.duplicated(['user_id', 'timestamp']).sum() - base.duplicated(['user_id', 'timestamp']).sum()),
}
print(json.dumps(out, indent=2))
