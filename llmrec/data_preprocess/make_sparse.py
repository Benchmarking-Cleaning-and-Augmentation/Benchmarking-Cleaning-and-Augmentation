"""Make a sparse copy of a prepared dataset by keeping a few random training items per user.

Mimics the sparsity of the paper's datasets (MovieLens subset: about 4.6 training interactions per
user) on our own split. val.json and test.json are unchanged, so results stay comparable with the
full dataset. Item-side files (features, LLM item attributes) are copied, since they don't depend on
the interactions; candidates, augmented samples and user profiles must be rebuilt.

Example:
    python data_preprocess/make_sparse.py --src data/ml1m --dst data/ml1m_sparse --per_user 5
"""
import argparse
import json
import os
import pickle
import random
import shutil

import numpy as np
import scipy.sparse as sp

ITEM_FILES = ['item_attribute.csv', 'item_id_map.csv', 'user_id_map.csv', 'text_feat.npy', 'image_feat.npy',
              'image_missing.npy', 'val.json', 'test.json', 'augmented_attribute_dict',
              'augmented_item_attribute_agg.csv', 'augmented_atttribute_embedding_dict']


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True)
    parser.add_argument('--dst', required=True)
    parser.add_argument('--per_user', type=int, default=5, help='Training items kept per user')
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    os.makedirs(args.dst, exist_ok=True)
    for name in ITEM_FILES:
        if os.path.exists(os.path.join(args.src, name)):
            shutil.copy(os.path.join(args.src, name), os.path.join(args.dst, name))

    train = json.load(open(os.path.join(args.src, 'train.json')))
    # keep the original order (by timestamp) among the sampled items
    sparse = {u: [v[j] for j in sorted(random.sample(range(len(v)), min(args.per_user, len(v))))] for u, v in train.items()}
    json.dump(sparse, open(os.path.join(args.dst, 'train.json'), 'w'))

    full_mat = pickle.load(open(os.path.join(args.src, 'train_mat'), 'rb'))
    rows = [int(u) for u, v in sparse.items() for _ in v]
    cols = [i for v in sparse.values() for i in v]
    train_mat = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=full_mat.shape)
    pickle.dump(train_mat, open(os.path.join(args.dst, 'train_mat'), 'wb'))

    n_users, n_items = train_mat.shape
    print(f'users={n_users} items={n_items} train={train_mat.nnz} ({train_mat.nnz / n_users:.1f}/user, '
          f'was {full_mat.nnz / n_users:.1f}) items with train data={(train_mat.getnnz(axis=0) > 0).sum()} '
          f'sparsity={1 - train_mat.nnz / (n_users * n_items):.5f}')


if __name__ == '__main__':
    main()
