"""Accuracy and popularity-bias metrics from saved top-k lists (results/*_top50.npz from main.py).

Metrics @K, train and val items already masked in the lists (ValRecall@20 is the model-selection score
main.py stored with the list, empty for lists from older runs):
  Recall       |hits| / |test items|, averaged over test users
  NDCG         binary relevance, ideal DCG over min(|test items|, K)
  ARP          average train popularity (interaction count) of the recommended items
  Gini         Gini coefficient of how often each item is recommended (all items, 0 = even)
  Coverage     share of all items recommended to at least one user
  TailRecall   Recall on tail test items only (tail = items outside the top --head_ratio by
               train popularity), averaged over users with at least one tail test item

--lightgcn exports the base LightGCN from build_candidates.py (lightgcn_base.pt) to a top-k file first,
as a check against the benchmark's LightGCN numbers.

Example:
    python eval_topk.py --dataset ml1m --runs llmrec aug0
    python eval_topk.py --dataset video_games --lightgcn --runs lightgcn_base llmrec
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--data_path', default=os.path.join(ROOT, 'data'))
    parser.add_argument('--runs', nargs='+', default=['llmrec'], help='run names (glob patterns ok): results/{dataset}_{run}_top50.npz')
    parser.add_argument('--k', type=int, default=20)
    parser.add_argument('--head_ratio', type=float, default=0.2, help='Most popular share of items counted as head')
    parser.add_argument('--lightgcn', action='store_true', help='Export lightgcn_base.pt to results/{dataset}_lightgcn_base_top50.npz')
    return parser.parse_args()


def load_split(path):
    return {int(u): v for u, v in json.load(open(path)).items()}


def export_lightgcn(data_dir, out_path, k=50):
    sys.path.insert(0, os.path.join(ROOT, 'data_preprocess'))
    from build_candidates import LightGCN, norm_adj
    train = load_split(os.path.join(data_dir, 'train.json'))
    val = load_split(os.path.join(data_dir, 'val.json'))
    test = load_split(os.path.join(data_dir, 'test.json'))
    n_users = len(pickle.load(open(os.path.join(data_dir, 'train_mat'), 'rb')).indptr) - 1
    n_items = np.load(os.path.join(data_dir, 'text_feat.npy'), mmap_mode='r').shape[0]
    model = LightGCN(n_users, n_items, 64, 3, norm_adj(train, n_users, n_items, 'cpu'))
    model.load_state_dict(torch.load(os.path.join(data_dir, 'lightgcn_base.pt'), map_location='cpu'))
    users = sorted(u for u in test if test[u])
    with torch.no_grad():
        u_emb, i_emb = model()
        topk = []
        for s in range(0, len(users), 4096):
            batch = users[s:s + 4096]
            scores = u_emb[batch] @ i_emb.T
            rows = [j for j, u in enumerate(batch) for _ in train.get(u, []) + val.get(u, [])]
            cols = [i for u in batch for i in train.get(u, []) + val.get(u, [])]
            scores[rows, cols] = -float('inf')
            topk.append(scores.topk(k, dim=1).indices.numpy())
    np.savez(out_path, users=np.array(users), items=np.concatenate(topk))
    print('saved', out_path)


def gini(counts):
    x = np.sort(counts.astype(float))
    n = len(x)
    if x.sum() == 0:
        return 0.0
    return float(((2 * np.arange(1, n + 1) - n - 1) * x).sum() / (n * x.sum()))


def evaluate(topk_path, train, test, n_items, k, head_ratio):
    data = np.load(topk_path)
    users, items = data['users'], data['items'][:, :k]
    pop = np.bincount([i for v in train.values() for i in v], minlength=n_items)
    n_head = int(round(n_items * head_ratio))
    tail = np.ones(n_items, dtype=bool)
    tail[np.argsort(-pop, kind='stable')[:n_head]] = False
    discount = 1.0 / np.log2(np.arange(2, k + 2))

    recall, ndcg, tail_recall = [], [], []
    for u, rec in zip(users, items):
        truth = set(test[int(u)])
        hit = np.array([i in truth for i in rec], dtype=float)
        recall.append(hit.sum() / len(truth))
        ndcg.append((hit * discount).sum() / discount[:min(len(truth), k)].sum())
        tail_truth = {i for i in truth if tail[i]}
        if tail_truth:
            tail_recall.append(len(tail_truth & set(rec.tolist())) / len(tail_truth))

    rec_counts = np.bincount(items.ravel(), minlength=n_items)
    return {
        'ValRecall@20': float(data['val_recall']) if 'val_recall' in data else float('nan'),
        f'Recall@{k}': float(np.mean(recall)),
        f'NDCG@{k}': float(np.mean(ndcg)),
        f'ARP@{k}': float(pop[items].mean()),
        f'Gini@{k}': gini(rec_counts),
        f'Coverage@{k}': float((rec_counts > 0).mean()),
        f'TailRecall@{k}': float(np.mean(tail_recall)),
    }


def main():
    args = parse_args()
    data_dir = os.path.join(args.data_path, args.dataset)
    train = load_split(os.path.join(data_dir, 'train.json'))
    test = load_split(os.path.join(data_dir, 'test.json'))
    n_items = np.load(os.path.join(data_dir, 'text_feat.npy'), mmap_mode='r').shape[0]
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    if args.lightgcn:
        export_lightgcn(data_dir, os.path.join(ROOT, 'results', f'{args.dataset}_lightgcn_base_top50.npz'))

    rows = []
    prefix = os.path.join(ROOT, 'results', f'{args.dataset}_')
    for pattern in args.runs:
        paths = sorted(glob.glob(f'{prefix}{pattern}_top50.npz'))
        if not paths:
            print('missing', f'{prefix}{pattern}_top50.npz')
        for path in paths:
            run = path[len(prefix):-len('_top50.npz')]
            rows.append((run, evaluate(path, train, test, n_items, args.k, args.head_ratio)))
    if not rows:
        return
    names = list(rows[0][1])
    width = max(16, max(len(run) for run, _ in rows) + 2)
    print(f'{args.dataset}'.ljust(width) + ''.join(n.rjust(15) for n in names))
    for run, m in rows:
        print(run.ljust(width) + ''.join((f'{m[n]:.1f}' if n.startswith('ARP') else f'{m[n]:.4f}').rjust(15) for n in names))
    out = os.path.join(ROOT, 'results', f'{args.dataset}_metrics@{args.k}.json')
    json.dump({run: m for run, m in rows}, open(out, 'w'), indent=1)
    print('saved', out)


if __name__ == '__main__':
    main()
