# More or Less? Benchmarking Data Cleaning and Augmentation for Popularity Bias in Recommendation

Data cleaning removes training interactions and data augmentation adds them. Both are used on sparse, popularity-skewed interaction logs, but published methods couple the data edit with their own training objective, so the effect of the edit itself on popularity bias is hard to read. This repository holds the code of a benchmark that keeps the model, the split and the popularity yardstick fixed and changes only the training data, under one edit budget (5 % of the training interactions). Every condition is scored on accuracy and on popularity bias.

It also contains **LLaRD+GCN**, three data edits that delete head interactions and add tail interactions only where an LLM and a trained LightGCN agree.

## What is compared

All data edits read only the training split and write an edited training file plus a manifest (`src/interventions/contract.py`). Head items are the top 20 % of items by interaction count in the original training data. This split is fixed before any edit and never recomputed.

| Condition | `--methods` name | Direction | Script | Extra input |
| --- | --- | --- | --- | --- |
| Baseline (unchanged data) | `baseline` | – | `src/intervene.py` | – |
| Uniform random pruning (Random −5 %) | `uniform_prune` | remove | `src/interventions/uniform_prune.py` | – |
| Head random drop | `head_random_drop` | remove | `src/interventions/head_random_drop.py` | – |
| LLaRD head drop | `llard_head_drop` | remove | `src/interventions/llard_head_drop.py` | LLM knowledge |
| HSD | `hsd` | remove | `src/interventions/hsd.py` | official HSD code |
| Random add (+5 %) | `random_add` | add | `src/intervene.py` | – |
| CoSeRec (Insert) | `coserec_insert` | add | `src/interventions/coserec_insert.py` | – |
| LLMRec | – | model level | `llmrec/` | official LLMRec code, LLM outputs |
| LLaRD+GCN head drop | `consensus_drop` | remove | `src/interventions/consensus_drop.py` | LLM knowledge, teacher |
| LLaRD+GCN tail add | `teacher_tail_add` | add | `src/interventions/teacher_tail_add.py` | LLM knowledge, teacher |
| LLaRD+GCN head-to-tail swap | `consensus_swap` | both | `src/interventions/consensus_swap.py` | LLM knowledge, teacher |
| GCN-only drop (ablation) | `gcn_drop` | remove | `src/interventions/gcn_drop.py` | teacher |
| GCN-only swap (ablation) | `gcn_swap` | both | `src/interventions/gcn_swap.py` | teacher |

- **LLaRD head drop** uses the LLM knowledge of LLaRD (Wang et al., WWW 2025) as a cleaning signal. It removes interactions with head items in the order noise < Low < Medium < unrated < High, then by ascending user–item preference cosine. Every user keeps at least one interaction. Head random drop removes the same number of head interactions at random.
- **HSD** (Zhang et al., CIKM 2022) runs the official model as a fixed-budget preprocessing step and removes the interactions its user- and sequence-consistency checks flag.
- **CoSeRec** (Liu et al., 2021) is used as its Insert operator only. Each insertion adds a co-occurrence neighbor of one of the user's items, time-stamped inside the user's span. The contrastive objective is not used.
- **LLMRec** (Wei et al., WSDM 2024) needs its own model, because its LLM profiles and item attributes only enter through the model. It is compared with the benchmark's LightGCN on the same split. The ablation without the LLM-generated user–item pairs isolates its data edit.
- **LLaRD+GCN.** The teacher is the unchanged-data LightGCN of the same seed. It never sees test data.
  - *Head drop* removes a head interaction only if the LLM marked it as noise **and** the teacher ranks it in the lower half of the user's own training items (at most 5 %).
  - *Tail add* gives each user as many tail items as the drop would remove from that user. The items are the user's highest-scored tail items under the teacher, minus those the LLM vetoes. An item is vetoed when its preference cosine to the user is below the median of the user's own items. Nothing is removed.
  - *Head-to-tail swap* applies both halves. Each added row inherits the removed row's timestamp and rating, so the training size stays nearly the same.
- **GCN-only controls** drop the LLM conditions (noise tier and veto) and keep everything else. They are run with the removal count of the matching LLaRD+GCN run.

The models (LightGCN, BPR and SASRec through RecBole) are configured once in `config/*.yaml`. The results reported for the study use LightGCN.

## Repository layout

```
config/            RecBole backbone settings (bpr, lightgcn, sasrec)
src/               data preparation, interventions, training, top-K export, metrics
  interventions/   one file per data edit, all following contract.py
run_grid.py        intervention -> training -> top-K -> scoring for many conditions
llard/             LLM knowledge generation (vLLM client, prompts) and teacher scores
llmrec/            setup script, patch and pipeline scripts for the official LLMRec code
analysis/          re-scoring with a fixed history mask, summary tables
scripts/           end-to-end run for one dataset
tests/             unit tests and a smoke test of the pipeline
```

## Setup

Python 3.10 or newer and a CUDA GPU for training.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # pick the build for your CUDA
pip install -r requirements.txt --no-deps
pip install -r requirements-runtime.txt
python -m pytest tests -q
```

`requirements.txt` pins RecBole 1.2.1 and is installed with `--no-deps`. Its own pins conflict with recent NumPy, SciPy and PyTorch, and `src/_compat.py` patches the few places that break.

The LLM stages need [vLLM](https://github.com/vllm-project/vllm) in a separate environment. No model weights are part of this repository. The generator (`Qwen/Qwen3.6-35B-A3B-FP8`) and the embedder (`Qwen/Qwen3-Embedding-8B`) are loaded from Hugging Face by vLLM and sentence-transformers.

## Data

Datasets are not redistributed. Prepare each one once into `data/<name>/`. This writes `train.csv`, `valid.csv`, `test.csv`, `item_stats.csv` (popularity and head/tail group) and `meta.json`.

**MovieLens-1M.** 5-core, per-user chronological 80/10/10 split.

```bash
mkdir -p data/raw && cd data/raw
wget https://files.grouplens.org/datasets/movielens/ml-1m.zip && unzip ml-1m.zip && cd ../..
python src/prepare_data.py --raw data/raw/ml-1m/ratings.dat --out data/ml1m
```

**Amazon Reviews 2023** (Video Games, CDs and Vinyl, Baby Products). The official 5-core leave-last-out splits are kept as they are. Download `<Category>.train.csv.gz`, `.valid.csv.gz` and `.test.csv.gz` from the `5core/last_out_w_his` benchmark files of [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/). The LLM stages also need the item metadata `meta_<Category>.jsonl.gz` in `data/raw/amazon/`, or a folder set with `LLARD_AMAZON_META_DIR`.

```bash
python src/prepare_presplit.py --train data/raw/amazon/Video_Games.train.csv.gz \
    --valid data/raw/amazon/Video_Games.valid.csv.gz --test data/raw/amazon/Video_Games.test.csv.gz \
    --out data/amazon_video_games
# same for CDs_and_Vinyl -> data/amazon_cds_and_vinyl, Baby_Products -> data/amazon_baby_products
```

| Dataset | Users | Items | Train interactions | 5 % budget | Head share of train |
| --- | ---: | ---: | ---: | ---: | ---: |
| MovieLens-1M | 6,040 | 3,416 | 799,721 | 39,986 | 64.8 % |
| Video Games | 94,762 | 25,612 | 625,062 | 31,253 | 71.2 % |
| CDs and Vinyl | 123,876 | 89,370 | 1,305,012 | 65,251 | 58.8 % |
| Baby Products | 150,777 | 36,013 | 939,529 | 46,976 | 73.9 % |

## Running the benchmark

The whole LightGCN study for one dataset, after the steps above:

```bash
bash scripts/run_benchmark.sh ml1m                     # seeds 1 2 3 by default
SEEDS="1" bash scripts/run_benchmark.sh amazon_baby_products
```

The script runs the steps below. Each can also be run by hand, and finished runs are skipped when a command is repeated.

1. **LLM knowledge** (LLaRD head drop, LLaRD+GCN, GCN-only controls): `bash llard/build_knowledge.sh <dataset>` writes `data/<dataset>/llard/edge_scores.csv` and the preference embeddings. See [`llard/README.md`](llard/README.md).
2. **Baseline and the edits**, for example:
   ```bash
   python run_grid.py --data data/ml1m --methods baseline uniform_prune head_random_drop llard_head_drop \
       random_add coserec_insert --backbones LightGCN --seeds 1 2 3 --budget_frac 0.05 \
       --runs runs/ml1m --results results/ml1m/edits.csv
   ```
   On the large Amazon sets, `--eval_step 5 --stopping_step 4` makes validation cheaper.
3. **Teacher scores** from the baseline checkpoint, then the LLaRD+GCN edits:
   ```bash
   python llard/teacher_scores.py --dataset ml1m --seed 1
   python run_grid.py --data data/ml1m --methods consensus_drop teacher_tail_add consensus_swap \
       --backbones LightGCN --seeds 1 --budget_frac 0.05 --runs runs/ml1m --results results/ml1m/ours.csv
   ```
4. **GCN-only controls** with the removal count of the LLaRD+GCN head drop of the same seed (`n_edits_actual` in its manifest, for example 30,293 on MovieLens-1M): `--methods gcn_drop gcn_swap --budget <count>`.
5. **HSD** needs the official code at the pinned revision:
   ```bash
   git clone https://github.com/zc-97/HSD .hsd-upstream
   git -C .hsd-upstream checkout 9c146a0829bdde98fcca7b3076fef40a00690580
   HSD_DEVICE=cuda python run_grid.py --data data/ml1m --methods hsd --backbones LightGCN --seeds 1 \
       --budget_frac 0.05 --runs runs/ml1m --results results/ml1m/hsd.csv
   ```
6. **LLMRec** runs in its own checkout of the official code. See [`llmrec/README.md`](llmrec/README.md).
7. **Re-score with a fixed history mask and summarize:**
   ```bash
   python analysis/fixed_mask_eval.py --dataset ml1m --mask original --out results/ml1m/original_mask.csv \
       --runs runs/ml1m/*-LightGCN-s*
   python analysis/summarize.py --scores results/ml1m/original_mask.csv
   ```

### Evaluation protocol

- Full ranking over the catalog, top-20 lists, early stopping on validation.
- Accuracy: Recall@20 and NDCG@20. Long-tail accuracy: Tail-Recall@20 (Recall over tail test items).
- Tail share: APLT (share of tail items in the lists, ↑) and ARP (mean training popularity of the recommended items, ↓).
- Catalog breadth: Coverage (share of items recommended to at least one user, ↑) and the exposure Gini index (↓).
- Popularity counts and the head/tail split always come from the original training data.
- **History mask.** The training export masks the *edited* training items at test time. An addition then hides its own added items, which are known non-test items, and a removal un-hides its deleted ones. On MovieLens-1M (16.5 test items per user) this changes Recall by several percent and can flip the sign of an addition's effect. `analysis/fixed_mask_eval.py` reloads each checkpoint and masks the *original* training and validation items for every condition. On the Amazon datasets (one test item per user) the two masks differ by about 0.1 % of Recall.

## Results

Relative change (%) of Recall@20 / Tail-Recall@20 versus the unchanged-data LightGCN (5 % budget, original history mask on MovieLens-1M).

| Condition | MovieLens-1M | Video Games | CDs and Vinyl | Baby Products |
| --- | --- | --- | --- | --- |
| Random −5 % | −2.9 / −11.7 | −4.4 / +5.9 | −2.2 / −4.1 | −3.4 / +1.7 |
| Head random drop | −1.2 / +23.6 | −2.9 / +4.9 | −3.0 / −1.6 | −3.4 / +16.7 |
| LLaRD head drop | −2.2 / +12.7 | −2.7 / +8.0 | −1.8 / +1.2 | −2.8 / +11.3 |
| LLaRD+GCN head drop | −0.3 / +8.2 | −1.8 / +12.8 | +1.7 / +2.4 | +2.3 / +14.9 |
| Random add +5 % | −7.2 / −10.3 | −5.3 / −10.8 | −9.8 / −16.5 | −2.5 / +4.6 |
| CoSeRec (Insert) | −1.7 / −8.1 | −1.7 / +0.7 | −3.1 / +3.0 | +0.6 / +5.1 |
| LLMRec | +0.7 / −14.5 | +1.8 / −22.5 | −0.4 / −13.1 | +6.7 / −49.7 |
| LLaRD+GCN tail add | −4.9 / +45.2 | −1.9 / +11.2 | −2.0 / +6.8 | +0.5 / +39.9 |
| LLaRD+GCN head-to-tail swap | −5.0 / +60.3 | −2.0 / +22.1 | −0.3 / +10.1 | −0.8 / +50.6 |

## Original methods

| Method | Paper | Code used here |
| --- | --- | --- |
| LLaRD | Wang et al., *Unleashing the Power of Large Language Model for Denoising Recommendation*, WWW 2025 | Knowledge generation re-implemented in `llard/` with adapted prompts. The LLaRD denoising model is not used. |
| HSD | Zhang et al., *Hierarchical Item Inconsistency Signal Learning for Sequence Denoising in Sequential Recommendation*, CIKM 2022 | Official code ([zc-97/HSD](https://github.com/zc-97/HSD)), cloned at run time. `src/interventions/hsd.py` is an adapter. |
| CoSeRec | Liu et al., *Contrastive Self-supervised Sequential Recommendation with Robust Augmentation*, 2021 | Insert operator re-implemented as a data edit in `src/interventions/coserec.py`. |
| LLMRec | Wei et al., *LLMRec: Large Language Models with Graph Augmentation for Recommendation*, WSDM 2024 | Official code ([HKUDS/LLMRec](https://github.com/HKUDS/LLMRec), Apache-2.0), cloned by `llmrec/setup.sh`, with `llmrec/patches/llmrec_benchmark.patch`. |
| LightGCN, BPR, SASRec | He et al., SIGIR 2020; Rendle et al., UAI 2009; Kang and McAuley, ICDM 2018 | [RecBole](https://github.com/RUCAIBox/RecBole) 1.2.1 |
