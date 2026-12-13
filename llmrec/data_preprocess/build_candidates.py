"""Train a LightGCN base recommender and save each user's top-k unseen items as `candidate_indices`.

LLM_augmentation_construct_prompt/gpt_ui_aug.py shows these candidates to the LLM, which picks
one liked and one disliked item per user (augmented_sample_dict).

Inputs  (data_dir):  train.json, val.json
Outputs (data_dir):  candidate_indices (pickled LongTensor, n_users x k), lightgcn_base.pt

Example:
    python data_preprocess/build_candidates.py --data_dir data/video_games
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default=os.path.join(ROOT, 'data/video_games'))
    parser.add_argument('--k', type=int, default=10, help='Candidates per user')
    parser.add_argument('--embed_size', type=int, default=64)
    parser.add_argument('--layers', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--reg', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=4096)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--eval_every', type=int, default=5)
    parser.add_argument('--patience', type=int, default=5, help='Evaluations without val improvement before stopping')
    parser.add_argument('--seed', type=int, default=2022)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return parser.parse_args()


def load_split(path):
    return {int(u): v for u, v in json.load(open(path)).items()}


class LightGCN(torch.nn.Module):
    def __init__(self, n_users, n_items, dim, layers, adj):
        super().__init__()
        self.n_users, self.n_items, self.layers, self.adj = n_users, n_items, layers, adj
        self.emb = torch.nn.Embedding(n_users + n_items, dim)
        torch.nn.init.normal_(self.emb.weight, std=0.1)

    def forward(self):
        x = self.emb.weight
        out = [x]
        for _ in range(self.layers):
            x = torch.sparse.mm(self.adj, x)
            out.append(x)
        x = torch.stack(out).mean(0)
        return x[:self.n_users], x[self.n_users:]


def norm_adj(train, n_users, n_items, device):
    rows = np.array([u for u, v in train.items() for _ in v])
    cols = np.array([i for v in train.values() for i in v]) + n_users
    r = np.concatenate([rows, cols])
    c = np.concatenate([cols, rows])
    deg = np.bincount(r, minlength=n_users + n_items).astype(np.float32)
    d_inv = np.power(np.maximum(deg, 1), -0.5)
    vals = d_inv[r] * d_inv[c]
    adj = torch.sparse_coo_tensor(np.stack([r, c]), vals, (n_users + n_items,) * 2)
    return adj.coalesce().to_sparse_csr().to(device)


def top_k(model, train, k, device, batch=4096):
    """Top-k items per user with training items masked out."""
    model.eval()
    with torch.no_grad():
        u_emb, i_emb = model()
        result = []
        for s in range(0, model.n_users, batch):
            users = range(s, min(s + batch, model.n_users))
            scores = u_emb[s:s + len(users)] @ i_emb.T
            r = [j for j, u in enumerate(users) for _ in train.get(u, [])]
            c = [i for u in users for i in train.get(u, [])]
            scores[r, c] = -float('inf')
            result.append(scores.topk(k, dim=1).indices.cpu())
    model.train()
    return torch.cat(result)


def recall_at(topk, target):
    hits = [len(set(topk[u].tolist()) & set(items)) / len(items) for u, items in target.items()]
    return float(np.mean(hits))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == 'cpu':
        torch.set_num_threads(min(32, os.cpu_count()))

    train = load_split(os.path.join(args.data_dir, 'train.json'))
    val = load_split(os.path.join(args.data_dir, 'val.json'))
    n_users = len(pickle.load(open(os.path.join(args.data_dir, 'train_mat'), 'rb')).indptr) - 1
    n_items = np.load(os.path.join(args.data_dir, 'text_feat.npy'), mmap_mode='r').shape[0]

    adj = norm_adj(train, n_users, n_items, args.device)
    model = LightGCN(n_users, n_items, args.embed_size, args.layers, adj).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    edge_u = torch.tensor([u for u, v in train.items() for _ in v])
    edge_i = torch.tensor([i for v in train.values() for i in v])
    n_edges = len(edge_u)
    print(f'users={n_users} items={n_items} edges={n_edges} device={args.device}')

    best, bad, best_path = -1.0, 0, os.path.join(args.data_dir, 'lightgcn_base.pt')
    for epoch in range(1, args.epochs + 1):
        t0, total = time.time(), 0.0
        perm = torch.randperm(n_edges)
        for s in range(0, n_edges, args.batch_size):
            idx = perm[s:s + args.batch_size]
            u, pos = edge_u[idx].to(args.device), edge_i[idx].to(args.device)
            neg = torch.randint(0, n_items, (len(idx),), device=args.device)  # uniform negatives, collisions are rare
            u_emb, i_emb = model()
            pos_score = (u_emb[u] * i_emb[pos]).sum(1)
            neg_score = (u_emb[u] * i_emb[neg]).sum(1)
            ego = model.emb.weight
            reg = (ego[u].norm(2).pow(2) + ego[n_users + pos].norm(2).pow(2) + ego[n_users + neg].norm(2).pow(2)) / len(idx)
            loss = F.softplus(neg_score - pos_score).mean() + args.reg * reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        msg = f'epoch {epoch:3d} loss {total / n_edges:.4f} ({time.time() - t0:.1f}s)'
        if epoch % args.eval_every == 0:
            r20 = recall_at(top_k(model, train, 20, args.device), val)
            msg += f' val recall@20 {r20:.4f}'
            if r20 > best:
                best, bad = r20, 0
                torch.save(model.state_dict(), best_path)
            else:
                bad += 1
        print(msg, flush=True)
        if bad >= args.patience:
            break

    model.load_state_dict(torch.load(best_path))
    candidates = top_k(model, train, args.k, args.device)
    print(f'best val recall@20 {best:.4f}, val recall@{args.k} of candidates {recall_at(candidates, val):.4f}')
    pickle.dump(candidates, open(os.path.join(args.data_dir, 'candidate_indices'), 'wb'))
    print('candidate_indices', tuple(candidates.shape))


if __name__ == '__main__':
    main()
