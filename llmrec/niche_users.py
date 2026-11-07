"""Accuracy for users by how niche their taste is, averaged over seeds of the final runs.

Niche score of a user = share of their train interactions on tail items (tail = items outside the
top --head_ratio by train popularity, as in eval_topk.py). Test users are split into fixed bins of this
score; per bin: Recall, NDCG, TailRecall and ARP @K of each model's top-k lists, mean over seeds.

Example:
    python niche_users.py --datasets ml1m ml1m_sparse
"""
import argparse
import json
import os

import numpy as np

from eval_topk import ROOT, load_split

MODELS = {'LightGCN': 'lgcn_s{}', 'LLMRec': 'final_llmrec_s{}', 'LLMRec w/o u-i aug': 'final_aug0_s{}'}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['ml1m', 'ml1m_sparse', 'video_games'])
    parser.add_argument('--seeds', nargs='+', default=['1', '2', '3'])
    parser.add_argument('--k', type=int, default=20)
    parser.add_argument('--head_ratio', type=float, default=0.2)
    parser.add_argument('--out', default='niche_users_summary.json', help='File name under results/')
    parser.add_argument('--bins', nargs='+', type=float, default=[0, 0.2, 0.4, 0.6, 1.01], help='Edges of the niche-score bins')
    return parser.parse_args()


def user_metrics(topk_path, train, test, tail, pop, k):
    """Per-user Recall, NDCG, TailRecall (nan without tail test items) and ARP, keyed by user."""
    data = np.load(topk_path)
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    out = {}
    for u, rec in zip(data['users'].tolist(), data['items'][:, :k]):
        truth = set(test[u])
        hit = np.array([i in truth for i in rec], dtype=float)
        tail_truth = {i for i in truth if tail[i]}
        out[u] = (hit.sum() / len(truth),
                  (hit * discount).sum() / discount[:min(len(truth), k)].sum(),
                  len(tail_truth & set(rec.tolist())) / len(tail_truth) if tail_truth else np.nan,
                  pop[rec].mean())
    return out


def main():
    args = parse_args()
    names = [f'Recall@{args.k}', f'NDCG@{args.k}', f'TailRecall@{args.k}', f'ARP@{args.k}']
    summary = {}
    for dataset in args.datasets:
        data_dir = os.path.join(ROOT, 'data', dataset)
        train = load_split(os.path.join(data_dir, 'train.json'))
        test = {u: v for u, v in load_split(os.path.join(data_dir, 'test.json')).items() if v}
        n_items = np.load(os.path.join(data_dir, 'text_feat.npy'), mmap_mode='r').shape[0]
        pop = np.bincount([i for v in train.values() for i in v], minlength=n_items)
        tail = np.ones(n_items, dtype=bool)
        tail[np.argsort(-pop, kind='stable')[:int(round(n_items * args.head_ratio))]] = False
        users = sorted(test)
        score = np.array([tail[train[u]].mean() if train.get(u) else 0.0 for u in users])
        group = np.digitize(score, args.bins[1:-1])

        print(f'\n{dataset}  (niche score = share of train interactions on tail items)')
        print('  ' + 'niche score'.ljust(14) + 'users'.rjust(7) + 'model'.rjust(26) + ''.join(n.rjust(15) for n in names))
        for model, pattern in MODELS.items():
            per_seed = []
            for seed in args.seeds:
                path = os.path.join(ROOT, 'results', f'{dataset}_{pattern.format(seed)}_top50.npz')
                if os.path.exists(path):
                    m = user_metrics(path, train, test, tail, pop, args.k)
                    per_seed.append(np.array([m[u] for u in users]))
            if not per_seed:
                print(f'  {model}: no runs yet')
                continue
            metrics = np.mean(per_seed, axis=0)
            for g in range(len(args.bins) - 1):
                idx = group == g
                if not idx.any():
                    continue
                values = np.nanmean(metrics[idx], axis=0)
                label = f'{args.bins[g]:.0%}-{min(args.bins[g + 1], 1):.0%}'
                summary.setdefault(dataset, {}).setdefault(label, {'users': int(idx.sum())})[model] = dict(zip(names, map(float, values)))
                cells = [f'{v:.1f}' if n.startswith('ARP') else f'{v:.4f}' for n, v in zip(names, values)]
                print('  ' + label.ljust(14) + str(int(idx.sum())).rjust(7) + f'{model} ({len(per_seed)})'.rjust(26) + ''.join(c.rjust(15) for c in cells))
    out = os.path.join(ROOT, 'results', args.out)
    json.dump(summary, open(out, 'w'), indent=1)
    print('\nsaved', out)


if __name__ == '__main__':
    main()
