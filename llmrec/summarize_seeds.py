"""Mean ± std over seeds of the final runs, in the layout of the benchmark tables.

Reads results/{dataset}_lgcn_s{seed}_top50.npz (LightGCN baseline per seed, see llmrec/README.md) and
results/{dataset}_final_{llmrec|aug0}_s{seed}_top50.npz (main.py --run_name final_..._s{seed}).

Example:
    python summarize_seeds.py
"""
import argparse
import json
import os

import numpy as np

from eval_topk import ROOT, evaluate, load_split


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['ml1m', 'video_games', 'ml1m_sparse'])
    parser.add_argument('--seeds', nargs='+', default=['1', '2', '3'])
    parser.add_argument('--k', type=int, default=20)
    parser.add_argument('--head_ratio', type=float, default=0.2)
    parser.add_argument('--out', default='final_seeds_summary.json', help='File name under results/')
    return parser.parse_args()


def main():
    args = parse_args()
    models = {'LightGCN': 'lgcn_s{}', 'LLMRec': 'final_llmrec_s{}', 'LLMRec w/o u-i aug': 'final_aug0_s{}'}
    summary = {}
    for dataset in args.datasets:
        data_dir = os.path.join(ROOT, 'data', dataset)
        train = load_split(os.path.join(data_dir, 'train.json'))
        test = load_split(os.path.join(data_dir, 'test.json'))
        n_items = np.load(os.path.join(data_dir, 'text_feat.npy'), mmap_mode='r').shape[0]
        print(f'\n{dataset}')
        for model, pattern in models.items():
            runs = []
            for seed in args.seeds:
                path = os.path.join(ROOT, 'results', f'{dataset}_{pattern.format(seed)}_top50.npz')
                if os.path.exists(path):
                    m = evaluate(path, train, test, n_items, args.k, args.head_ratio)
                    m.pop('ValRecall@20', None)
                    runs.append(m)
            if not runs:
                print(f'  {model:<20} no runs yet')
                continue
            names = list(runs[0])
            stats = {n: (float(np.mean([r[n] for r in runs])), float(np.std([r[n] for r in runs]))) for n in names}
            summary.setdefault(dataset, {})[model] = {'seeds': len(runs), **stats}
            cells = [f'{mu:.1f}±{sd:.1f}' if n.startswith('ARP') else f'{mu:.4f}±{sd:.4f}' for n, (mu, sd) in stats.items()]
            if model == 'LightGCN':
                print('  ' + 'model (seeds)'.ljust(24) + ''.join(n.rjust(17) for n in names))
            print('  ' + f'{model} ({len(runs)})'.ljust(24) + ''.join(c.rjust(17) for c in cells))
    out = os.path.join(ROOT, 'results', args.out)
    json.dump(summary, open(out, 'w'), indent=1)
    print('\nsaved', out)


if __name__ == '__main__':
    main()
