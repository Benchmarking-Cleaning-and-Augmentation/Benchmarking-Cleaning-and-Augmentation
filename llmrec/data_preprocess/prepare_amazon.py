"""Convert an Amazon Reviews 2023 split (e.g. Video_Games) into the LLMRec data layout.

Inputs  (raw_dir):  {name}.train.csv / .valid.csv / .test.csv, meta_{name}.jsonl.gz
Outputs (out_dir):  train.json, val.json, test.json, train_mat,
                    item_attribute.csv, user_id_map.csv, item_id_map.csv,
                    text_feat.npy, image_feat.npy, image_missing.npy

Example:
    CUDA_VISIBLE_DEVICES=6 python data_preprocess/prepare_amazon.py --name Video_Games --out_dir data/video_games
"""
import argparse
import gzip
import json
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import scipy.sparse as sp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_dir', default=os.path.join(ROOT, '../../dataset'), help='Folder with the CSV splits and meta file')
    parser.add_argument('--name', default='Video_Games', help='Amazon category name used in the file names')
    parser.add_argument('--out_dir', default=os.path.join(ROOT, 'data/video_games'), help='LLMRec data folder to write')
    parser.add_argument('--image_cache', default=None, help='Where downloaded images are kept (default: {raw_dir}/images/{name})')
    parser.add_argument('--text_model', default='sentence-transformers/all-mpnet-base-v2')
    parser.add_argument('--clip_model', default='openai/clip-vit-base-patch32')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--download_workers', type=int, default=32)
    parser.add_argument('--skip_text', action='store_true')
    parser.add_argument('--skip_image', action='store_true')
    return parser.parse_args()


def clean(s):
    return ' '.join(str(s).split()) if s else ''


# ---------------------------------------------------------------- step 0: ids, splits, graph
def build_interactions(args):
    splits = {s: pd.read_csv(os.path.join(args.raw_dir, f'{args.name}.{s}.csv'), usecols=['user_id', 'parent_asin'])
              for s in ['train', 'valid', 'test']}

    users = sorted(set().union(*[set(df.user_id) for df in splits.values()]))
    items = sorted(set().union(*[set(df.parent_asin) for df in splits.values()]))
    user2id = {u: i for i, u in enumerate(users)}
    item2id = {a: i for i, a in enumerate(items)}

    out = {}
    for split, file_name in [('train', 'train.json'), ('valid', 'val.json'), ('test', 'test.json')]:
        df = splits[split]
        uid = df.user_id.map(user2id).values
        iid = df.parent_asin.map(item2id).values
        d = {}
        for u, i in zip(uid, iid):  # csv rows are in chronological order per user
            d.setdefault(int(u), []).append(int(i))
        out[split] = d
        json.dump({str(u): v for u, v in d.items()}, open(os.path.join(args.out_dir, file_name), 'w'))

    rows = [u for u, v in out['train'].items() for _ in v]
    cols = [i for v in out['train'].values() for i in v]
    train_mat = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(users), len(items)))
    pickle.dump(train_mat, open(os.path.join(args.out_dir, 'train_mat'), 'wb'))

    pd.DataFrame({'id': range(len(users)), 'user_id': users}).to_csv(os.path.join(args.out_dir, 'user_id_map.csv'), index=False)
    pd.DataFrame({'id': range(len(items)), 'parent_asin': items}).to_csv(os.path.join(args.out_dir, 'item_id_map.csv'), index=False)

    print(f'users={len(users)} items={len(items)} train={train_mat.nnz} '
          f'val={sum(map(len, out["valid"].values()))} test={sum(map(len, out["test"].values()))} '
          f'density={train_mat.nnz / (len(users) * len(items)):.6f}')
    return item2id


def load_meta(args, item2id):
    meta = [None] * len(item2id)
    with gzip.open(os.path.join(args.raw_dir, f'meta_{args.name}.jsonl.gz'), 'rt') as f:
        for line in tqdm(f, desc='meta'):
            o = json.loads(line)
            i = item2id.get(o['parent_asin'])
            if i is not None:
                meta[i] = o
    missing = sum(m is None for m in meta)
    assert missing == 0, f'{missing} items have no metadata'
    return meta


def item_genre(o):
    # categories[0] is the top-level category ("Video Games"), the rest is the useful path
    cats = [c for c in (o.get('categories') or [])[1:] if c]
    return ' > '.join(cats) or clean(o.get('main_category')) or 'Unknown'


def write_item_attribute(args, meta):
    # columns follow the MovieLens layout the augmentation scripts read: names=['id', 'title', 'genre']
    df = pd.DataFrame({
        'id': range(len(meta)),
        'title': [clean(o.get('title')) or 'Unknown title' for o in meta],
        'genre': [item_genre(o) for o in meta],
    })
    df.to_csv(os.path.join(args.out_dir, 'item_attribute.csv'), index=False, header=False)


# ---------------------------------------------------------------- step 1: modality features
def item_text(o, max_chars=2000):
    parts = [clean(o.get('title')), item_genre(o)]
    if o.get('store'):
        parts.append('Brand: ' + clean(o['store']))
    parts += [clean(x) for x in (o.get('features') or [])]
    parts += [clean(x) for x in (o.get('description') or [])]
    return '. '.join(p for p in parts if p)[:max_chars]


def build_text_feat(args, meta):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.text_model, device='cuda')
    texts = [item_text(o) for o in meta]
    feats = model.encode(texts, batch_size=args.batch_size, show_progress_bar=True, convert_to_numpy=True)
    np.save(os.path.join(args.out_dir, 'text_feat.npy'), feats.astype(np.float32))
    print('text_feat', feats.shape)


def main_image_url(o):
    imgs = o.get('images') or []
    imgs = sorted(imgs, key=lambda x: x.get('variant') != 'MAIN')
    for img in imgs:
        url = img.get('large') or img.get('hi_res')
        if url:
            return url
    return None


def download(url, path, retries=3):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return True
    for k in range(retries):
        try:
            r = requests.get(url, timeout=20)
            if r.status_code == 200 and r.content:
                with open(path + '.tmp', 'wb') as f:
                    f.write(r.content)
                os.replace(path + '.tmp', path)
                return True
        except requests.RequestException:
            pass
        time.sleep(1 + k)
    return False


def build_image_feat(args, meta):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    cache = args.image_cache or os.path.join(args.raw_dir, 'images', args.name)
    os.makedirs(cache, exist_ok=True)
    paths = [os.path.join(cache, f'{o["parent_asin"]}.jpg') for o in meta]
    urls = [main_image_url(o) for o in meta]

    jobs = [(u, p) for u, p in zip(urls, paths) if u]
    with ThreadPoolExecutor(args.download_workers) as ex:
        list(tqdm(ex.map(lambda x: download(*x), jobs), total=len(jobs), desc='download'))

    model = CLIPModel.from_pretrained(args.clip_model).cuda().eval()
    processor = CLIPProcessor.from_pretrained(args.clip_model)
    dim = model.config.projection_dim
    feats = np.zeros((len(meta), dim), dtype=np.float32)
    missing = np.ones(len(meta), dtype=bool)

    def open_image(p):
        try:
            return Image.open(p).convert('RGB')
        except Exception:
            return None

    for start in tqdm(range(0, len(meta), args.batch_size), desc='clip'):
        idx = list(range(start, min(start + args.batch_size, len(meta))))
        loaded = [(i, open_image(paths[i])) for i in idx if os.path.exists(paths[i])]
        loaded = [(i, im) for i, im in loaded if im is not None]
        if not loaded:
            continue
        inputs = processor(images=[im for _, im in loaded], return_tensors='pt').to('cuda')
        with torch.no_grad():
            out = model.get_image_features(**inputs).float().cpu().numpy()
        for (i, _), v in zip(loaded, out):
            feats[i] = v
            missing[i] = False

    if missing.any():
        feats[missing] = feats[~missing].mean(0)
    np.save(os.path.join(args.out_dir, 'image_feat.npy'), feats)
    np.save(os.path.join(args.out_dir, 'image_missing.npy'), missing)
    print('image_feat', feats.shape, 'missing images:', int(missing.sum()))


if __name__ == '__main__':
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    item2id = build_interactions(args)
    meta = load_meta(args, item2id)
    write_item_attribute(args, meta)
    if not args.skip_text:
        build_text_feat(args, meta)
    if not args.skip_image:
        build_image_feat(args, meta)
