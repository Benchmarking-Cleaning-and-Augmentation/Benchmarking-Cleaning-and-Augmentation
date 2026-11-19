import importlib.util, sys, json, pandas as pd
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
S = sys.argv[1]; ROOT = sys.argv[2]
orig = load('orig', S + '/orig/sequences.py'); pat = load('patched', S + '/patched/sequences.py')
D = ROOT + '/data/amazon_baby_products/'
valid = pd.read_csv(D + 'valid.csv'); test = pd.read_csv(D + 'test.csv')
out = {}
for seed in (1, 2, 3):
    train = pd.read_csv(f'{ROOT}/runs/baby_products/interventions/random_drop-s{seed}/train_edited.csv')
    r = {}
    try:
        so = orig.build_sequences(train, valid, test, 50); r['orig_validate'] = orig.validate(so, train, valid, test, 50)
    except Exception as e:
        so = None; r['orig_validate'] = f'EXC {type(e).__name__}: {e}'
    sp = pat.build_sequences(train, valid, test, 50); r['patched_validate'] = pat.validate(sp, train, valid, test, 50)
    r['patched_rows'] = {k: len(v) for k, v in sp.items()}
    if so is not None:
        r['orig_rows'] = {k: len(v) for k, v in so.items()}
        r['tables_identical'] = all(so[k].reset_index(drop=True).equals(sp[k].reset_index(drop=True)) for k in so)
    out[f'seed{seed}'] = r
print(json.dumps(out, indent=1, default=str)[:3500])
