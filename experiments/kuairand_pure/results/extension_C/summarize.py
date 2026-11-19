"""Summarize Pure session C seeds 1 (locked) and 2,3 (extension) side by side. Reads only committed result files."""
import csv, json, statistics as st
from pathlib import Path
R = Path(__file__).resolve().parents[1]
def load(path, seed_filter=None):
    out = {}
    for r in csv.DictReader(open(path)):
        if r['eval_source'] not in ('standard_test', 'random_test', 'standard_valid'): continue
        out.setdefault((r['model'], int(r['seed'])), {})[(r['eval_source'], r['metric'], r['K'])] = float(r['value'])
        out[(r['model'], int(r['seed']))]['best_epoch'] = int(r['best_epoch'])
    return out
d = load(R/'session_C/metrics.csv')
for m in ('BPR', 'LightGCN'):
    for s in (2, 3):
        d.update(load(R/f'extension_C/random_add-{m}-s{s}.metrics.csv'))
epochs = {}
for m in ('BPR', 'LightGCN'):
    for s in (2, 3):
        man = json.load(open(R/f'extension_C/random_add-{m}-s{s}.manifest.json')); epochs[(m, s)] = man['epochs_trained']
cols = [('standard_valid','user_weighted_auc','valid_GAUC'),('standard_test','user_weighted_auc','standard_test_GAUC'),('random_test','user_weighted_auc','random_test_GAUC'),
        ('standard_test','pooled_auc','standard_test_pooled_AUC'),('random_test','pooled_auc','random_test_pooled_AUC')]
rows = []
for (m, s), v in sorted(d.items()):
    row = {'model': m, 'seed': s, 'locked_run': s == 1, 'best_epoch': v['best_epoch'], 'epochs_trained': epochs.get((m, s), '')}
    for src, met, name in cols: row[name] = v[(src, met, '')]
    rows.append(row)
for m in ('BPR', 'LightGCN'):
    rs = [r for r in rows if r['model'] == m]
    mean = {'model': m, 'seed': 'mean', 'locked_run': '', 'best_epoch': '', 'epochs_trained': ''}
    sd = {'model': m, 'seed': 'std(n-1)', 'locked_run': '', 'best_epoch': '', 'epochs_trained': ''}
    for _, _, name in cols:
        xs = [r[name] for r in rs]; mean[name] = st.mean(xs); sd[name] = st.stdev(xs)
    rows += [mean, sd]
with open(Path(__file__).with_name('summary_seeds.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
