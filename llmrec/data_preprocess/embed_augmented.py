"""Embed the LLM-generated text from llm_augment.py (the embedding steps of the gpt_*.py scripts).

  augmented_user_profiling_dict      -> augmented_user_init_embedding        {uid: vector}
  augmented_item_attribute_agg.csv   -> augmented_atttribute_embedding_dict  {attribute: {iid: vector}}

The original used OpenAI text-embedding-ada-002; this uses the same local sentence-transformers
model as text_feat.npy. Attribute keys are title, genre + the three generated attributes, and must
match the keys main.py builds augmented_total_embed_dict with.

Example:
    python data_preprocess/embed_augmented.py --data_dir data/ml1m --domain movie
"""
import argparse
import os
import pickle

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from llm_augment import DOMAINS


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--domain', choices=DOMAINS, required=True)
    parser.add_argument('--text_model', default='sentence-transformers/all-mpnet-base-v2')
    parser.add_argument('--batch_size', type=int, default=256)
    return parser.parse_args()


def main():
    args = parse_args()
    names = ['title', 'genre'] + DOMAINS[args.domain]['attr_names']
    model = SentenceTransformer(args.text_model, device='cuda' if torch.cuda.is_available() else 'cpu')
    encode = lambda texts: model.encode(list(texts), batch_size=args.batch_size, show_progress_bar=True, convert_to_numpy=True)

    profiles = pickle.load(open(os.path.join(args.data_dir, 'augmented_user_profiling_dict'), 'rb'))
    users = sorted(profiles)
    user_emb = dict(zip(users, encode(profiles[u] for u in users)))
    pickle.dump(user_emb, open(os.path.join(args.data_dir, 'augmented_user_init_embedding'), 'wb'))
    print('augmented_user_init_embedding', len(user_emb), user_emb[users[0]].shape)

    agg = pd.read_csv(os.path.join(args.data_dir, 'augmented_item_attribute_agg.csv'), names=['id'] + names, keep_default_na=False)
    attr_emb = {name: dict(zip(agg.id, encode(agg[name].astype(str)))) for name in names}
    pickle.dump(attr_emb, open(os.path.join(args.data_dir, 'augmented_atttribute_embedding_dict'), 'wb'))
    print('augmented_atttribute_embedding_dict', {k: len(v) for k, v in attr_emb.items()})


if __name__ == '__main__':
    main()
