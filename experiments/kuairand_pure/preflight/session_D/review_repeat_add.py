"""Session D preflight review for KuaiRand-Pure repeat_add. Read-only: writes no split, edit or model file.

Uses only the standard log rows whose original `date` is in the pure-v1 train range (20220408-20220417),
restricted to is_click=1, and the pure-v1 eligibility rule (>=2 train positives per user). These numbers are
a review of the official files, not the locked shared preparation; the lock produced by session A governs.

usage: python -I review_repeat_add.py <KuaiRand-Pure/data dir> > repeat_add-review.json
"""
import json, math, sys
import numpy as np, pandas as pd

d = sys.argv[1].rstrip('/') + '/'
df = pd.read_csv(d + 'log_standard_4_08_to_4_21_pure.csv')
df['row'] = np.arange(len(df))
cols = [c for c in df.columns if c != 'row']
out = {'source_file': 'log_standard_4_08_to_4_21_pure.csv', 'rows_total': len(df)}

# date field vs time_ms (reported only; pure-v1 uses the original date field and must not convert it)
ts = pd.to_datetime(df.time_ms, unit='ms', utc=True)
d8 = ts.dt.tz_convert('Asia/Shanghai').dt.strftime('%Y%m%d').astype(int)
mis = df[d8 != df.date]
out['date_field'] = {
    'min': int(df.date.min()), 'max': int(df.date.max()),
    'note': 'file name says 4_08 but the earliest date value is 20220409',
    'time_ms_min_utc8': str(ts.min().tz_convert('Asia/Shanghai')),
    'share_equal_to_time_ms_utc8_date': round(float((d8 == df.date).mean()), 6),
    'share_equal_to_time_ms_utc_date': round(float((ts.dt.strftime('%Y%m%d').astype(int) == df.date).mean()), 6),
    'rows_date_not_equal_utc8_date': len(mis),
    'mismatch_hourmin_values': {str(k): int(v) for k, v in mis.hourmin.value_counts().items()},
    'mismatch_pattern': 'date is the next calendar day of the UTC+8 time and hourmin=0; UTC+8 clock 21:56-23:59',
}
tr_mask = (df.date >= 20220408) & (df.date <= 20220417)
va_mask = (df.date >= 20220418) & (df.date <= 20220421)
out['train_valid_boundary_by_time_ms'] = {
    'train_date_rows_with_time_ms_after_first_valid_event': int((df[tr_mask].time_ms > df[va_mask].time_ms.min()).sum()),
    'valid_date_rows_with_time_ms_before_last_train_event': int((df[va_mask].time_ms < df[tr_mask].time_ms.max()).sum()),
    'note': 'date split and time_ms order disagree around 2022-04-17 22:00-24:00 UTC+8',
}

tr = df[tr_mask]
pos = tr[tr.is_click == 1]
cnt = pos.groupby('user_id').size()
elig = cnt[cnt >= 2].index
pe = pos[pos.user_id.isin(elig)]
N = len(pe)
pairs = pe.groupby(['user_id', 'video_id'])
n_pairs = pairs.ngroups
full_dup = int(pe.duplicated(cols).sum())
same_t = int(pe.duplicated(['user_id', 'video_id', 'time_ms']).sum())
real = int((pairs.time_ms.nunique() - 1).sum())
gap_h = pe.drop_duplicates(['user_id', 'video_id', 'time_ms']).sort_values('time_ms') \
          .groupby(['user_id', 'video_id']).time_ms.diff().dropna() / 3.6e6
out['train_positives'] = {
    'train_period_rows': int(tr_mask.sum()), 'click_rate': round(float(tr.is_click.mean()), 6),
    'positive_events_all_users': len(pos), 'eligible_users(>=2 positives)': int(len(elig)),
    'excluded_users(<2 positives)': int((cnt < 2).sum()),
    'N_eligible_positive_events': N, 'vocab_items': int(pe.video_id.nunique()),
    'unique_user_item_pairs': n_pairs,
    'whole_file_all_column_duplicate_rows': int(df.duplicated(cols).sum()),
}
out['natural_repeats'] = {
    'extra_events(N-unique_pairs)': N - n_pairs,
    'a_identical_rows_all_columns(logging_duplicate_suspect)': full_dup,
    'b_same_user_item_time_ms_other_columns_differ': same_t - full_dup,
    'c_real_repeat_views_distinct_time_ms': real,
    'pairs_with_real_repeat_view': int((pairs.time_ms.nunique() >= 2).sum()),
    'real_repeat_gap_hours_q10_q50_q90': [round(float(x), 3) for x in gap_h.quantile([.1, .5, .9])],
    'pair_event_count_histogram': {str(k): int(v) for k, v in pairs.size().value_counts().sort_index().items()},
    'identical_rows_adjacent_share(row_gap=1)': round(float(
        (pe[pe.duplicated(cols, keep=False)].groupby(cols).row.agg(lambda r: r.max() - r.min()) == 1).mean()), 4),
}
k = math.floor(0.05 * N)
p0 = (1 - 1 / N) ** k
out['repeat_add_expectation'] = {
    'budget_k=floor(0.05N)': k,
    'existing_sampler': 'src/intervene.py repeat_add: rng.choice(len(train), k, replace=True); copies keep all columns incl. time_ms',
    'expected_distinct_source_events': round(N * (1 - p0), 1),
    'expected_source_events_copied_2plus_times': round(N * (1 - p0 - k / N * (1 - 1 / N) ** (k - 1)), 1),
    'note': 'expectation under uniform with-replacement sampling; the locked edit file defines the actual counts',
}
print(json.dumps(out, indent=1, ensure_ascii=False))
