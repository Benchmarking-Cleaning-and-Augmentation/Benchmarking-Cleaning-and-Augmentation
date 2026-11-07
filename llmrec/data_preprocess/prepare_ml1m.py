"""Convert the ml1m temporal split into the LLMRec data layout.

Inputs  (raw_dir):  ml1m_train.csv / ml1m_valid.csv / ml1m_test.csv (user_id,item_id,rating,timestamp),
                    movies.dat from GroupLens ml-1m (MovieID::Title (Year)::Genre|Genre, latin-1)
Outputs (out_dir):  train.json, val.json, test.json, train_mat,
                    item_attribute.csv, user_id_map.csv, item_id_map.csv,
                    text_feat.npy, image_feat.npy, image_missing.npy

ML-1M has no poster images, so image_feat.npy is a copy of text_feat.npy and
image_missing.npy is all True. Replace both if poster features are added later.

Example:
    python data_preprocess/prepare_ml1m.py --out_dir data/ml1m
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_dir', default=os.path.join(ROOT, '../../dataset'), help='Folder with ml1m_*.csv and movies.dat')
    parser.add_argument('--out_dir', default=os.path.join(ROOT, 'data/ml1m'), help='LLMRec data folder to write')
    parser.add_argument('--text_model', default='sentence-transformers/all-mpnet-base-v2')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--device', default=None, help='Defaults to cuda when available, else cpu')
    parser.add_argument('--skip_text', action='store_true')
    return parser.parse_args()


# ---------------------------------------------------------------- step 0: ids, splits, graph
def build_interactions(args):
    splits = {s: pd.read_csv(os.path.join(args.raw_dir, f'ml1m_{s}.csv'))
              for s in ['train', 'valid', 'test']}

    users = sorted(set().union(*[set(df.user_id) for df in splits.values()]))
    items = sorted(set().union(*[set(df.item_id) for df in splits.values()]))
    user2id = {u: i for i, u in enumerate(users)}
    item2id = {a: i for i, a in enumerate(items)}

    out = {}
    for split, file_name in [('train', 'train.json'), ('valid', 'val.json'), ('test', 'test.json')]:
        # stable sort keeps the csv order for interactions that share a timestamp
        df = splits[split].sort_values(['user_id', 'timestamp'], kind='stable')
        d = {}
        for u, i in zip(df.user_id.map(user2id).values, df.item_id.map(item2id).values):
            d.setdefault(int(u), []).append(int(i))
        out[split] = d
        json.dump({str(u): v for u, v in d.items()}, open(os.path.join(args.out_dir, file_name), 'w'))

    rows = [u for u, v in out['train'].items() for _ in v]
    cols = [i for v in out['train'].values() for i in v]
    train_mat = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(users), len(items)))
    pickle.dump(train_mat, open(os.path.join(args.out_dir, 'train_mat'), 'wb'))

    pd.DataFrame({'id': range(len(users)), 'user_id': users}).to_csv(os.path.join(args.out_dir, 'user_id_map.csv'), index=False)
    pd.DataFrame({'id': range(len(items)), 'item_id': items}).to_csv(os.path.join(args.out_dir, 'item_id_map.csv'), index=False)

    print(f'users={len(users)} items={len(items)} train={train_mat.nnz} '
          f'val={sum(map(len, out["valid"].values()))} test={sum(map(len, out["test"].values()))} '
          f'density={train_mat.nnz / (len(users) * len(items)):.6f}')
    return items


def load_movies(args, items):
    movies = pd.read_csv(os.path.join(args.raw_dir, 'movies.dat'), sep='::', engine='python',
                         names=['movie_id', 'title', 'genres'], encoding='latin-1').set_index('movie_id')
    missing = set(items) - set(movies.index)
    assert not missing, f'{len(missing)} items are not in movies.dat'
    movies = movies.loc[items].reset_index()
    movies['genre'] = movies.genres.str.replace('|', ', ', regex=False)
    return movies


def write_item_attribute(args, movies):
    # same layout the augmentation scripts read: names=['id', 'title', 'genre']
    df = pd.DataFrame({'id': range(len(movies)), 'title': movies.title, 'genre': movies.genre})
    df.to_csv(os.path.join(args.out_dir, 'item_attribute.csv'), index=False, header=False)


# ---------------------------------------------------------------- step 1: modality features
def build_text_feat(args, movies):
    import torch
    from sentence_transformers import SentenceTransformer
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model = SentenceTransformer(args.text_model, device=device)
    texts = [f'{t}. Genres: {g}' for t, g in zip(movies.title, movies.genre)]
    feats = model.encode(texts, batch_size=args.batch_size, show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    np.save(os.path.join(args.out_dir, 'text_feat.npy'), feats)
    np.save(os.path.join(args.out_dir, 'image_feat.npy'), feats)
    np.save(os.path.join(args.out_dir, 'image_missing.npy'), np.ones(len(feats), dtype=bool))
    print('text_feat', feats.shape, 'image_feat = text_feat (no posters in ML-1M)', f'device={device}')


if __name__ == '__main__':
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    items = build_interactions(args)
    movies = load_movies(args, items)
    write_item_attribute(args, movies)
    if not args.skip_text:
        build_text_feat(args, movies)
