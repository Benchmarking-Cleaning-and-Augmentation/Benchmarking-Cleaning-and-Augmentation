#!/usr/bin/env python3
"""Build a uniform per-combination view of the raw result folders.

Raw folders (`results/session_*`, `results/extension_*`) are the immutable provenance: the locked
KuaiRand-Pure audit and several run scripts point at them, so they are never moved or edited.
This script COPIES the small per-run files into

    <dataset>/results_by_combo/<method>/<backbone>/seed<k>/

so that seeds 1, 2 and 3 of one (method, backbone) combination live in one folder with the same
file names everywhere. Re-running it regenerates the whole `results_by_combo` tree.

Usage: python experiments/build_results_by_combo.py [--dataset baby_products|kuairand_pure]
"""
import argparse, csv, io, json, re, shutil, sys, tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKBONES = ['BPR', 'LightGCN', 'SASRec']
METHODS = ['baseline', 'random_drop', 'random_add', 'repeat_add', 'uniform_prune', 'coserec']
METHOD_ALIAS = {'coserec_insert': 'coserec', 'uniform_augmentation': 'random_add', 'baseline-0': 'baseline'}
SEEDS = [1, 2, 3]
MAX_BYTES = 2_000_000                   # large artifacts (top-k archives, tarballs) stay in the raw folder
SKIP_DIRS = ('smoke_', 'extension_D_seed1_equivalence')
SKIP_SUBDIRS = {'archives', 'outputs'}
RUN = re.compile(r'(?P<m>[A-Za-z_]+?)(?:-(?:0|5pct))?-(?P<b>BPR|LightGCN|SASRec)-s(?P<s>\d)(?P<rest>(?:[.\-].*)?)$')
SHARED = re.compile(r'^(?P<k>environment|resolved-config|data-sha256|data-meta)(?:-s(?P<s>\d))?(?P<ext>\.(?:json|txt))$')
EDIT = re.compile(r'^(?:intervene-)?(?P<m>[a-z_]+?)(?:-s(?P<s>\d))?(?P<rest>[.\-].*)?$')


def norm_method(m):
    return METHOD_ALIAS.get(m, m)


def run_of(name):
    """Return (method, backbone, seed, remainder) if `name` is a run-specific file name."""
    stem = name
    m = RUN.search(stem)
    if not m:
        return None
    meth = norm_method(m['m'])
    if meth not in METHODS:
        return None
    return meth, m['b'], int(m['s']), m['rest'] or ''


def dest_for(rest, rel_parts):
    """Map the remainder of a run-specific file name to its normalized destination name."""
    r = rest.lstrip('.-')
    if 'attempt' in r:
        return 'attempts/' + r
    table = [('recbole-train.log.txt', 'recbole-train.log.txt'), ('epochs.csv', 'epochs.csv'), ('log.txt', 'log.txt'),
             ('log', 'log.txt'), ('manifest.json', 'manifest.json'), ('metrics.csv', 'metrics.csv'), ('csv', 'metrics.csv'),
             ('metrics.json', 'metrics.json'), ('resolved_config.json', 'resolved_config.json')]
    for suf, out in table:
        if r == suf:
            return out
    if r == 'json' and 'manifests' in rel_parts:
        return 'manifest.json'
    if r in ('edit-manifest.json', 'edit_manifest.json'):
        return 'edit/edit_manifest.json'
    return 'extra/' + (r or 'file')


def edit_dest(base):
    for key, out in (('provenance', 'edit/provenance.json'), ('intervention', 'edit/intervention.json'),
                     ('edit-manifest', 'edit/edit_manifest.json'), ('edit_manifest', 'edit/edit_manifest.json')):
        if key in base:
            return out
    if base.startswith('intervene'):
        return 'edit/intervene.log'
    return None


class Builder:
    def __init__(self, dataset):
        self.ds = dataset
        self.root = HERE / dataset
        self.raw = self.root / 'results'
        # extra seeds of some runs were published outside <dataset>/results (they needed a forked, lock-free runner)
        self.extra_roots = {'kuairand_pure': [HERE / 'kuairand_pure_extra_seeds' / 'results']}.get(dataset, [])
        self.out = self.root / 'results_by_combo'
        self.files = defaultdict(dict)       # (m,b,s) -> {dest: (src_path, bytes|None)}
        self.sources = defaultdict(set)      # (m,b,s) -> raw dirs
        self.warn = []
        self.weights = defaultdict(list)     # (m,b,s) -> weight/checkpoint entries

    def put(self, key, dest, src=None, data=None):
        cur = self.files[key].get(dest)
        new_bytes = data if data is not None else src.read_bytes()
        if cur is not None:
            if cur[1] != new_bytes:
                self.warn.append(f'{key} {dest}: kept {cur[0]}, ignored differing {src}')
            return
        self.files[key][dest] = (str(src.relative_to(HERE)) if src else 'extracted', new_bytes)

    def raw_dirs(self):
        # seed-1 session folders first, then extensions, so the locked audit copy wins on conflicts
        dirs = [d for d in sorted(self.raw.iterdir()) if d.is_dir() and not d.name.startswith(SKIP_DIRS) and 'summary' not in d.name]
        dirs = sorted(dirs, key=lambda d: (not d.name.startswith('session_'), d.name))
        for root in self.extra_roots:
            dirs += sorted({p.parent for p in root.rglob('*') if p.is_file() and not p.name.startswith('.')})
        return dirs

    def scan(self):
        for d in self.raw_dirs():
            files = [p for p in d.rglob('*') if p.is_file() and not (set(p.relative_to(d).parts[:-1]) & SKIP_SUBDIRS)]
            runs_here = set()
            for p in files:
                r = run_of(p.name)
                if r:
                    runs_here.add(r[:3])
            for p in files:
                if p.stat().st_size > MAX_BYTES:
                    continue
                rel_parts = p.relative_to(d).parts[:-1]
                r = run_of(p.name)
                if r:
                    meth, b, s, rest = r
                    self.put((meth, b, s), dest_for(rest, rel_parts), p)
                    self.sources[(meth, b, s)].add(self.label(d))
                    continue
                self.aggregate_or_edit(d, p, runs_here)
            # a single-run folder: attach unnamed leftovers (interrupted attempts, review notes, ...)
            if len(runs_here) == 1:
                key = next(iter(runs_here))
                for p in files:
                    if p.stat().st_size > MAX_BYTES or run_of(p.name):
                        continue
                    if re.search(r'attempt|interrupt|INTERRUPT', p.name) and not p.name.startswith('queue'):
                        self.put(key, 'attempts/' + p.name, p)

    def label(self, d):
        return str(d.relative_to(self.root)) if d.is_relative_to(self.root) else str(d.relative_to(HERE))

    def aggregate_or_edit(self, d, p, runs_here):
        name = p.name
        runs = sorted(runs_here)
        if name in ('metrics.csv',) and self.ds == 'baby_products':
            for row in csv.DictReader(io.StringIO(p.read_text())):
                key = self.key_from_row(row)
                if key:
                    self.put(key, 'metrics.csv', p, self.row_csv(row))
                    self.sources[key].add(self.label(d))
        elif re.fullmatch(r'(?:training-)?status(?:-s\d)?(?:\.attempt.*)?\.json', name):
            try:
                js = json.loads(p.read_text())
            except Exception:
                return
            if isinstance(js, dict) and not isinstance(js.get('runs'), dict) and js and all(run_of(k) for k in js):
                js = {'runs': js}                       # run names as top-level keys
            if isinstance(js, dict) and isinstance(js.get('runs'), dict):
                for rn, ent in js['runs'].items():
                    r = run_of(rn)
                    if r and not (isinstance(ent, dict) and ent.get('state') in ('aborted', 'interrupted', 'running') and
                                  r[:3] in self.files and 'status.json' in self.files[r[:3]]):
                        key = r[:3]
                        if isinstance(ent, dict) and ent.get('state') == 'completed':
                            self.files[key].pop('status.json', None)   # a completed entry replaces an aborted one
                        self.put(key, 'status.json', p, (json.dumps(ent, indent=2, ensure_ascii=False) + '\n').encode())
            elif isinstance(js, dict) and js.get('run_name') and run_of(js['run_name']):
                self.put(run_of(js['run_name'])[:3], 'status.json', p)
        elif name == 'weights.json':
            try:
                js = json.loads(p.read_text())
            except Exception:
                return
            ents = js if isinstance(js, list) else [dict(v, backbone=k) if isinstance(v, dict) else {'backbone': k, 'value': v} for k, v in js.items()]
            for e in ents:
                text = json.dumps(e)
                hit = [k for k in runs if k[1] == e.get('backbone')] if not run_of_in(text) else [run_of_in(text)]
                if len(hit) == 1:
                    self.weights[hit[0]].append(e)
                    self.sources[hit[0]].add(self.label(d))
        elif name == 'edited-train-sha256.json':
            try:
                js = json.loads(p.read_text())
            except Exception:
                return
            if isinstance(js, dict):
                for k, v in js.items():
                    mm = re.match(r'(?P<m>[a-z_]+)-s(?P<s>\d)', k)
                    if mm and isinstance(v, str):
                        for key in runs:
                            if key[0] == norm_method(mm['m']) and key[2] == int(mm['s']):
                                self.put(key, 'edit/edited_train_sha256.json', p, (json.dumps({'edited_train_sha256': v}, indent=2) + '\n').encode())
        elif SHARED.match(name):
            mm = SHARED.match(name)
            out = {'environment': 'environment', 'resolved-config': 'resolved_config', 'data-sha256': 'data_sha256', 'data-meta': 'data_meta'}[mm['k']] + mm['ext']
            for key in runs:
                if mm['s'] is None or key[2] == int(mm['s']):
                    self.put(key, 'env/' + out, p)
        else:
            base = name
            dest = edit_dest(base)
            if not dest:
                return
            mm = EDIT.match(base.replace('intervene-', '', 1) if base.startswith('intervene-') else base)
            if not mm or norm_method(mm['m']) not in METHODS:
                return
            meth = norm_method(mm['m'])
            for key in runs:
                if key[0] == meth and (mm['s'] is None or key[2] == int(mm['s'])):
                    self.put(key, dest, p)

    def key_from_row(self, row):
        r = run_of(row.get('run_name', '') or '')
        return r[:3] if r else None

    @staticmethod
    def row_csv(row):
        row = {k: v for k, v in row.items() if k not in ('data_dir', 'run_dir')}
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
        return buf.getvalue().encode()

    # ---- output ---------------------------------------------------------------------------------------------
    def write(self):
        # top-50 recommendation files (`top50.csv.gz`, or `top50.csv.gz.part-NN` when split below 100 MB) are
        # placed by hand from the machine that trained the run, not copied from the raw folders: keep them.
        kept, stash = [], Path(tempfile.mkdtemp())
        if self.out.exists():
            for i, f in enumerate(sorted(self.out.glob('*/*/seed*/top50*'))):
                tmp = stash / str(i)
                shutil.move(str(f), tmp)
                kept.append((tmp, f.relative_to(self.out)))
            shutil.rmtree(self.out)
        for key, ents in self.weights.items():
            self.files[key]['weights.json'] = ('extracted', (json.dumps(ents, indent=2, ensure_ascii=False) + '\n').encode())
        for key, files in sorted(self.files.items()):
            m, b, s = key
            d = self.out / m / b / f'seed{s}'
            for dest, (src, data) in files.items():
                path = d / dest
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            srcs = sorted(self.sources[key]) or ['?']
            (d / 'SOURCE.md').write_text(f'# {m} × {b} · seed {s}\n\nRaw result folders this run was collected from (immutable provenance):\n\n'
                                         + ''.join(f'- `{x}/`\n' for x in srcs) + '\nGenerated by `experiments/build_results_by_combo.py`.\n')
        for tmp, rel in kept:                      # put the hand-placed top-50 files back
            dst = self.out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp), dst)
        shutil.rmtree(stash, ignore_errors=True)
        self.summaries()
        for w in self.warn:
            print('WARN', w, file=sys.stderr)

    def summaries(self):
        allrows, grid = [], {}
        for m in METHODS:
            for b in BACKBONES:
                rows = []
                for s in SEEDS:
                    d = self.out / m / b / f'seed{s}'
                    row = self.summary_row(d, m, b, s) if (d / 'metrics.csv').exists() else None
                    grid[(m, b, s)] = row
                    if row:
                        rows.append(row)
                if rows:
                    p = self.out / m / b / 'summary_seeds.csv'
                    with p.open('w', newline='') as f:
                        w = csv.DictWriter(f, fieldnames=list(rows[0]))
                        w.writeheader(); w.writerows(rows)
                allrows += rows
        with (self.out / 'all_runs.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)
        core = ['metrics.csv', 'manifest.json', 'log.txt', 'status.json']
        with (self.out / 'missing_files.csv').open('w', newline='') as f:
            w = csv.writer(f); w.writerow(['method', 'backbone', 'seed'] + core)
            for m in METHODS:
                for b in BACKBONES:
                    for s in SEEDS:
                        d = self.out / m / b / f'seed{s}'
                        w.writerow([m, b, s] + [('ok' if (d / c).exists() else 'MISSING in raw') for c in core])
        keycol = 'test_ndcg@20' if self.ds == 'baby_products' else 'standard_test_user_weighted_auc'
        lines = [f'# {self.ds} · 조합별 결과 (seed 1·2·3)\n',
                 '`<method>/<backbone>/seed<k>/`에 같은 조합의 seed가 모여 있습니다. 원본(provenance)은 `../results/`의 session_*/extension_* 폴더이며 그대로 두었습니다. '
                 '이 폴더는 `experiments/build_results_by_combo.py`가 원본에서 복사해 만든 것이라 직접 고치지 말고 스크립트를 다시 실행하세요.\n',
                 '각 seed 폴더: `metrics.csv` · `manifest.json` · `status.json` · `log.txt` · `resolved_config.json` · `env/`(환경·데이터 해시) · `edit/`(편집 manifest·provenance·train SHA-256) · `attempts/`(재시작·중단 로그) · `weights.json`(가중치 위치, 업로드 상태) · `SOURCE.md`. 원본에 해당 파일이 없으면 그 칸은 비어 있으며(만들어 내지 않음) 목록은 [missing_files.csv](missing_files.csv)에 있습니다. KuaiRand-Pure는 편집 정보가 `manifest.json` 안에 있어 `edit/`가 없습니다.\n',
                 'seed 1은 잠긴 18회 감사의 대상이고 seed 2·3은 그 밖의 추가 seed입니다. 큰 파일(top-k 보관본 등)은 원본에서 복사하지 않습니다. 단, 학습한 머신에서 직접 넣은 `top50.csv.gz`(top-50 추천)는 seed 폴더에 두며 재생성해도 유지됩니다(100MB를 넘으면 `top50.csv.gz.part-NN`으로 쪼갬). 가중치·이벤트 점수 파일은 올리지 않습니다.\n',
                 f'`{keycol}`는 조합별 seed 간 비교용 대표 지표이며, 전체 지표는 각 폴더의 `metrics.csv`에 있습니다.\n',
                 f'| method | backbone | seed 1 | seed 2 | seed 3 |', '|---|---|---:|---:|---:|']
        missing = 0
        for m in METHODS:
            for b in BACKBONES:
                cells = []
                for s in SEEDS:
                    r = grid[(m, b, s)]
                    if r:
                        cells.append(f'[{float(r[keycol]):.4f}]({m}/{b}/seed{s}/)')
                    else:
                        cells.append('**없음**'); missing += 1
                lines.append(f'| {m} | {b} | ' + ' | '.join(cells) + ' |')
        lines.append(f'\n빠진 칸: {missing}개 / 54개\n')
        (self.out / 'README.md').write_text('\n'.join(lines))
        print(self.ds, 'runs:', len(allrows), 'missing cells:', missing)

    def summary_row(self, d, m, b, s):
        rows = list(csv.DictReader((d / 'metrics.csv').open()))
        status = {}
        if (d / 'status.json').exists():
            try:
                status = json.loads((d / 'status.json').read_text())
            except Exception:
                pass
        base = {'method': m, 'backbone': b, 'seed': s}
        if self.ds == 'baby_products':
            r = rows[0]
            base.update(best_epoch=r['best_epoch'], best_valid_ndcg20=r['best_valid_score'],
                        **{'test_' + k: r[k] for k in ('recall@20', 'ndcg@20', 'arp@20', 'gini@20', 'coverage@20', 'tail_recall@20')},
                        n_users_ranked=r['n_users_ranked'], state=status.get('state', ''))
            return base
        def val(src, metric, K=''):
            for r in rows:
                if r['eval_source'] == src and r['metric'] == metric and (r['K'] == K or (K and r['K'] and float(r['K']) == float(K))) :
                    return r['value']
            return ''
        r0 = rows[0]
        base.update(best_epoch=r0['best_epoch'], best_valid_gauc=r0['best_valid_gauc'], edit_budget=r0['actual_edit_budget'])
        for src in ('standard_test', 'random_test'):
            for met in ('pooled_auc', 'user_weighted_auc', 'macro_user_auc'):
                base[f'{src}_{met}'] = val(src, met)
        for met in ('Recall', 'NDCG'):
            base[f'standard_test_{met}@20'] = val('standard_test', met, '20')
        base['state'] = status.get('state', '')
        return base


def run_of_in(text):
    m = re.search(r'(?:[A-Za-z_]+)(?:-(?:0|5pct))?-(?:BPR|LightGCN|SASRec)-s\d', text)
    if not m:
        return None
    r = run_of(m.group(0))
    return r[:3] if r else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['baby_products', 'kuairand_pure'], default=None)
    a = ap.parse_args()
    for ds in ([a.dataset] if a.dataset else ['baby_products', 'kuairand_pure']):
        b = Builder(ds)
        b.scan()
        b.write()


if __name__ == '__main__':
    main()
