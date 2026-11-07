"""Two checks on why LLM augmentation helps or not.

1. LLM pick quality: how often the item the LLM picked as liked (augmented_sample_dict[u][0]) or
   disliked ([u][1]) is a real future interaction (in val or test), compared with each candidate
   rank of the base LightGCN (candidate_indices). A good augmentor's liked pick should beat rank 1,
   its disliked pick should be below the average candidate.
2. User groups: Recall/NDCG@K of saved top-k lists (results/*_top50.npz) per group of test users,
   split into quantiles by number of training interactions.

Example:
    python diagnose.py --dataset video_games --runs lightgcn_base llmrec aug0
"""
import argparse
import json
import os
import pickle

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--data_path', default=os.path.join(ROOT, 'data'))
    parser.add_argument('--runs', nargs='+', default=['lightgcn_base', 'llmrec', 'aug0'])
    parser.add_argument('--k', type=int, default=20)
    parser.add_argument('--groups', type=int, default=5, help='Number of user groups by training interactions')
    return parser.parse_args()


def load_split(path):
    return {int(u): v for u, v in json.load(open(path)).items()}


def pick_quality(data_dir, future):
    candidates = pickle.load(open(os.path.join(data_dir, 'candidate_indices'), 'rb')).tolist()
    samples = pickle.load(open(os.path.join(data_dir, 'augmented_sample_dict'), 'rb'))
    users = [u for u in samples if future.get(u)]
    hit = lambda u, i: i in future[u]
    k = len(candidates[0])
    by_rank = [np.mean([hit(u, candidates[u][r]) for u in users]) for r in range(k)]
    liked = np.mean([hit(u, samples[u][0]) for u in users])
    disliked = np.mean([hit(u, samples[u][1]) for u in users])
    pos_rank = np.bincount([candidates[u].index(samples[u][0]) for u in users], minlength=k) / len(users)
    neg_rank = np.bincount([candidates[u].index(samples[u][1]) for u in users], minlength=k) / len(users)

    print(f'-- LLM pick quality: share of users whose pick is in val or test ({len(users)} users)')
    print(f'   LLM liked pick     {liked:.4f}')
    print(f'   LLM disliked pick  {disliked:.4f}')
    print(f'   LightGCN rank 1    {by_rank[0]:.4f}')
    print(f'   any candidate avg  {np.mean(by_rank):.4f}')
    print('   hit rate by LightGCN rank   ' + ' '.join(f'{x:.3f}' for x in by_rank))
    print('   LLM liked pick by rank      ' + ' '.join(f'{x:.3f}' for x in pos_rank))
    print('   LLM disliked pick by rank   ' + ' '.join(f'{x:.3f}' for x in neg_rank))


def user_groups(dataset, train, test, runs, k, n_groups):
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    lists = {}
    for run in runs:
        path = os.path.join(ROOT, 'results', f'{dataset}_{run}_top50.npz')
        if os.path.exists(path):
            data = np.load(path)
            lists[run] = dict(zip(data['users'].tolist(), data['items'][:, :k]))
    if not lists:
        return
    users = sorted(set.intersection(*(set(v) for v in lists.values())))
    counts = np.array([len(train.get(u, [])) for u in users])
    if counts.min() == counts.max():
        print(f'-- user groups: every user has {counts[0]} training items, skipped')
        return
    edges = np.quantile(counts, np.linspace(0, 1, n_groups + 1))
    group = np.clip(np.searchsorted(edges, counts, side='right') - 1, 0, n_groups - 1)

    print(f'-- Recall@{k} / NDCG@{k} by user group (training interactions per user)')
    print('   group'.ljust(22) + 'users'.rjust(7) + ''.join(run.rjust(22) for run in lists))
    for g in range(n_groups):
        idx = np.where(group == g)[0]
        if len(idx) == 0:
            continue
        cells = []
        for run, rec in lists.items():
            r, n = [], []
            for j in idx:
                u = users[j]
                truth = set(test[u])
                hit = np.array([i in truth for i in rec[u]], dtype=float)
                r.append(hit.sum() / len(truth))
                n.append((hit * discount).sum() / discount[:min(len(truth), k)].sum())
            cells.append(f'{np.mean(r):.4f} / {np.mean(n):.4f}')
        label = f'   {counts[idx].min()}-{counts[idx].max()}'
        print(label.ljust(22) + str(len(idx)).rjust(7) + ''.join(c.rjust(22) for c in cells))


def main():
    args = parse_args()
    data_dir = os.path.join(args.data_path, args.dataset)
    train = load_split(os.path.join(data_dir, 'train.json'))
    val = load_split(os.path.join(data_dir, 'val.json'))
    test = load_split(os.path.join(data_dir, 'test.json'))
    future = {u: set(val.get(u, [])) | set(test.get(u, [])) for u in set(val) | set(test)}
    print(f'===== {args.dataset}')
    pick_quality(data_dir, future)
    user_groups(args.dataset, train, {u: v for u, v in test.items() if v}, args.runs, args.k, args.groups)


if __name__ == '__main__':
    main()
