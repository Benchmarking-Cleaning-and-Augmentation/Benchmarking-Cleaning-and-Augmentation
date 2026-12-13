# LLMRec as a model-level condition

This folder runs LLMRec (Wei et al., *LLMRec: Large Language Models with Graph
Augmentation for Recommendation*, WSDM 2024) on the benchmark splits.
Upstream code: https://github.com/HKUDS/LLMRec, pinned at commit
`169f361408dedc2334b6aac9ff7a8d016cc84230`. The upstream code is not
redistributed here. `setup.sh` clones it and applies a small patch. The
upstream license (Apache-2.0) is in the clone as `LICENSE.txt`.

## What LLMRec does here

1. A LightGCN model is trained on the original training split. Its top-10
   unseen items per user are the candidates (`build_candidates.py`).
2. An LLM sees each user's history and the 10 candidates and picks one liked
   and one disliked item. This gives one extra (user, positive, negative) pair
   per user (`augmented_sample_dict`).
3. The LLM also writes a profile per user and three attributes per item. Their
   text embeddings are side features of the model.
4. LLMRec's main model (LightGCN backbone) trains on the original interactions.
   In each batch a share of users (`--aug_sample_rate`, upstream default 0.1)
   also gets its LLM pair as an extra BPR sample.

The LLM pairs are used only inside LLMRec's training loss. The training file
itself is never edited. So LLMRec is a model-level condition, not a data edit
like the other methods of the benchmark.

Ablation "LLMRec w/o u-i aug": the same model with `--aug_sample_rate=0.0`. It
keeps the profile and attribute side features but uses no LLM pairs.

## Setup

```bash
bash llmrec/setup.sh                        # clone into llmrec/LLMRec
LLMREC_DIR=/some/path bash llmrec/setup.sh  # or somewhere else
```

The script clones upstream, checks out the pinned commit, applies
`patches/llmrec_benchmark.patch` with `git apply`, and copies
`data_preprocess/`, `eval_topk.py` and `summarize_seeds.py` into the checkout.
It can be run again: an existing clone is reused and an applied patch is
skipped. All commands below run from the checkout root (`cd llmrec/LLMRec`).
The scripts use paths relative to it (`data/<dataset>`, `results/`).

Python packages: PyTorch, NumPy, SciPy, pandas, sentence-transformers,
transformers (CLIP, Amazon images only), requests, tqdm, Pillow. `llm_augment.py`
also needs vLLM. Text features use `sentence-transformers/all-mpnet-base-v2`
and Amazon image features use `openai/clip-vit-base-patch32`. No model weights
are shipped.

## Changes made by the patch

`main.py`

- Model selection and early stopping use validation Recall@20. Upstream used
  the test set for this. The test set is evaluated only when validation
  improves.
- At every new best validation score the top-50 list of each test user is
  saved to `results/{dataset}_{run_name}_top50.npz` (arrays `users`, `items`,
  `val_recall`). Training and validation items are masked out of these lists.
  The file left at the end belongs to the best validation checkpoint.
- `CUDA_VISIBLE_DEVICES` is kept when already set. It is set to `0` (or
  `--gpu_id`) only when empty.
- The item attribute keys are read from `augmented_atttribute_embedding_dict`
  instead of being hard-coded for MovieLens and Netflix, so other datasets
  work.
- The augmented embeddings stay in memory instead of a pickle round trip
  through the data folder, so parallel runs on one dataset do not share files.
  `augmented_sample_dict` is loaded once instead of every batch.

`utility/metrics.py`: `np.asfarray` is replaced with `np.asarray(..., dtype=float)`
(removed in NumPy 2). The metric definitions are unchanged.

`utility/parser.py`: adds `--run_name` (name of the saved top-50 file).

The per-epoch log lines still use the upstream metric code: only training
items are masked and NDCG uses upstream's ideal DCG. Reported numbers are
computed from the saved top-50 lists instead (see below). There, NDCG uses
binary relevance with an ideal DCG over min(|test items|, K).

## Pipeline

The LLMRec dataset names below are `ml1m`, `video_games`, `baby_products` and
`cds_and_vinyl`. The benchmark folders are `data/ml1m`,
`data/amazon_video_games`, `data/amazon_baby_products` and
`data/amazon_cds_and_vinyl` in the repository root, which is `../..` from the
checkout.

### 1. Prepare data

The input is the same train / valid / test split as the benchmark's
`data/<dataset>/{train,valid,test}.csv` (columns
`user_id,item_id,rating,timestamp`). Only the file names and one column name
differ.

MovieLens-1M. `prepare_ml1m.py` reads `ml1m_train.csv`, `ml1m_valid.csv`,
`ml1m_test.csv` (columns `user_id,item_id,rating,timestamp`) and `movies.dat`
from the GroupLens ml-1m archive (`MovieID::Title::Genres`, latin-1) in
`--raw_dir`.

```bash
BENCH=../..
mkdir -p raw/ml1m
for s in train valid test; do cp $BENCH/data/ml1m/$s.csv raw/ml1m/ml1m_$s.csv; done
cp $BENCH/data/raw/ml-1m/movies.dat raw/ml1m/      # wherever ml-1m was unpacked
python data_preprocess/prepare_ml1m.py --raw_dir raw/ml1m --out_dir data/ml1m
```

Amazon Reviews 2023. `prepare_amazon.py` reads `{name}.train.csv`,
`{name}.valid.csv`, `{name}.test.csv` (columns `user_id,parent_asin`, other
columns ignored, rows in time order per user) and the metadata file
`meta_{name}.jsonl.gz` in `--raw_dir`. The benchmark folder stores the same
rows with `parent_asin` renamed to `item_id`, so rename it back:

```bash
mkdir -p raw/video_games
for s in train valid test; do
  python -c "import sys, pandas as pd; pd.read_csv(sys.argv[1], dtype=str).rename(columns={'item_id': 'parent_asin'}).to_csv(sys.argv[2], index=False)" \
    $BENCH/data/amazon_video_games/$s.csv raw/video_games/Video_Games.$s.csv
done
cp /path/to/meta_Video_Games.jsonl.gz raw/video_games/   # Amazon Reviews 2023 metadata
python data_preprocess/prepare_amazon.py --raw_dir raw/video_games --name Video_Games --out_dir data/video_games
```

The unzipped original leave-last-out files (`Video_Games.train.csv.gz` and so
on, the input of the benchmark's `src/prepare_presplit.py`) can be used
directly instead. The same goes for `Baby_Products` and `CDs_and_Vinyl`.
`prepare_amazon.py` downloads one product image per item from the URLs in the
metadata for the image features (`image_feat.npy`, needed by `main.py`).
ML-1M has no images, so its image features are a copy of the text features.

Both scripts write `train.json`, `val.json`, `test.json`, `train_mat`,
`item_attribute.csv`, `user_id_map.csv`, `item_id_map.csv`, `text_feat.npy`,
`image_feat.npy` and `image_missing.npy` to `data/<dataset>/`.

### 2. Candidates

```bash
python data_preprocess/build_candidates.py --data_dir data/ml1m
```

Trains a LightGCN (64 dimensions, 3 layers, BPR, early stopping on validation
Recall@20, `--seed 2022`) and saves each user's top-10 unseen items as
`candidate_indices`, plus the model as `lightgcn_base.pt`.

### 3. LLM generation

```bash
python data_preprocess/llm_augment.py --data_dir data/ml1m --domain movie
python data_preprocess/llm_augment.py --data_dir data/video_games --domain game
```

This is a batched vLLM version of upstream's three
`LLM_augmentation_construct_prompt/gpt_*.py` scripts. It writes
`augmented_sample_dict`, `augmented_user_profiling_dict`,
`augmented_attribute_dict`, `augmented_item_attribute_agg.csv` and
`llm_augment_stats.json` (number of unparsable answers that got a fallback).
The generator is `Qwen/Qwen3.6-35B-A3B-FP8` (default of `--model`). Download
the weights from Hugging Face yourself and pass the model id or a local path
to `--model`. Use `--tp` for tensor parallelism over several GPUs and
`--limit_users` for a small test run. `--domain` holds the prompt wording:
`movie` (ML-1M) and `game` (Video Games). For another category add an entry
with the same keys to `DOMAINS` in `llm_augment.py`.

### 4. Embeddings of the generated text

```bash
python data_preprocess/embed_augmented.py --data_dir data/ml1m --domain movie
```

Writes `augmented_user_init_embedding` and
`augmented_atttribute_embedding_dict`. Upstream used OpenAI
`text-embedding-ada-002`. This uses the same sentence-transformers model as
`text_feat.npy`.

### 5. Training

```bash
for seed in 1 2 3; do
  python main.py --dataset ml1m --run_name final_llmrec_s$seed --seed $seed \
      --lr 5e-4 --user_cat_rate 1.0 --early_stopping_patience 10
  python main.py --dataset ml1m --run_name final_aug0_s$seed --seed $seed \
      --lr 5e-4 --user_cat_rate 0.5 --early_stopping_patience 10 --aug_sample_rate=0.0
done
```

Hyperparameters used (all other flags at upstream defaults):

| Dataset | Variant | `--lr` | `--user_cat_rate` | `--early_stopping_patience` | `--weight_size` | `--aug_sample_rate` |
|---|---|---|---|---|---|---|
| ML-1M | LLMRec | 5e-4 | 1.0 | 10 | default | default (0.1) |
| ML-1M | w/o u-i aug | 5e-4 | 0.5 | 10 | default | 0.0 |
| Video Games | LLMRec | 5e-4 | 0.5 | 10 | `'[64,64,64]'` | default (0.1) |
| Video Games | w/o u-i aug | 5e-4 | 0 | 10 | `'[64,64,64]'` | 0.0 |
| Baby Products | as Video Games | 5e-4 | 0.5 | 10 | `'[64,64,64]'` | as Video Games |
| CDs and Vinyl | as Video Games | 5e-4 | 1.0 | 10 | `'[64,64,64]'` | as Video Games |

For Baby Products and CDs and Vinyl, `--user_cat_rate` was chosen on the
validation set. Validation runs every epoch, so the patience counts epochs.
Seeds 1, 2 and 3 are passed with `--seed`. The data, the candidates and the
LLM generation are made once and are the same for all seeds.

### 6. Scoring

```bash
python eval_topk.py --dataset ml1m --runs 'final_*'
python summarize_seeds.py --datasets ml1m video_games baby_products cds_and_vinyl
```

`eval_topk.py` scores `results/{dataset}_{run}_top50.npz` at K=20: Recall,
NDCG, ARP, Gini, Coverage and TailRecall. Head is the top 20% of items by
original training count, the rest is tail. It writes
`results/{dataset}_metrics@20.json`. `--lightgcn` also exports the candidate
LightGCN as `lightgcn_base` for a sanity check.

`summarize_seeds.py` prints mean and standard deviation over seeds for
`final_llmrec_s{seed}`, `final_aug0_s{seed}` and the LightGCN baseline
`lgcn_s{seed}`. The baseline files are not produced in this folder. They are
the benchmark's LightGCN top-50 lists in the same `.npz` format (`users` and
`items` as LLMRec indices, mapped through `user_id_map.csv` and
`item_id_map.csv`). Without them that row prints "no runs yet".

`make_sparse.py` makes an optional sparser copy of a prepared dataset (a few
training items per user, same validation and test). Candidates, LLM pairs and
profiles must then be rebuilt for it.

## How results were compared

LLMRec changes the model, not the data. So it is compared with the
benchmark's RecBole LightGCN baseline (no data edit) on the same split, not
with the data edits on equal terms. The reported numbers re-score the saved
top-50 lists with the benchmark's own metric code (`src/metrics.py` through
`src/evaluate.py`), so every condition uses the same metric definitions,
popularity counts and head/tail partition. To do that, map the indices back
to the original ids and write a `topk.csv` (`user_id,rank,item_id`):

```bash
python - data/ml1m results/ml1m_final_llmrec_s1_top50.npz ../../runs/llmrec/ml1m_s1 <<'EOF'
import os, sys
import numpy as np, pandas as pd
data_dir, npz, out_dir = sys.argv[1:4]
z = np.load(npz)
users = pd.read_csv(os.path.join(data_dir, 'user_id_map.csv'), dtype=str).iloc[:, 1].to_numpy()
items = pd.read_csv(os.path.join(data_dir, 'item_id_map.csv'), dtype=str).iloc[:, 1].to_numpy()
n, k = z['items'].shape
os.makedirs(out_dir, exist_ok=True)
pd.DataFrame({'user_id': users[np.repeat(z['users'], k)],
              'rank': np.tile(np.arange(1, k + 1), n),
              'item_id': items[z['items'].ravel()]}).to_csv(os.path.join(out_dir, 'topk.csv'), index=False)
EOF
cd ../.. && python src/evaluate.py --data data/ml1m --run runs/llmrec/ml1m_s1 --results results/llmrec.csv
```

`eval_topk.py` is a quick check inside the checkout. It computes its own head
set from `train.json`, so ties at the head boundary can be broken differently
from the benchmark's `item_stats.csv`. The reported numbers come from
`src/evaluate.py`.
