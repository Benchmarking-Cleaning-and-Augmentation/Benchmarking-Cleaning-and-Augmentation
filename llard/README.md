# LLaRD-style LLM knowledge

This folder generates the LLM knowledge of LLaRD (Wang et al., WWW 2025) for
each benchmark dataset. In this repository the knowledge is used only as a
**data-cleaning signal**: it decides which training interactions an edit
removes or vetoes. The LLaRD denoising model itself is not trained.

Two kinds of knowledge are produced, following the paper:

- **Preference knowledge** (Sec. 3.1): an LLM profile and up to 5 keywords for
  every user and item, and an embedding of profile + keywords.
- **Relation knowledge** (Sec. 3.2): a user-centric chain of thought (CoT).
  Step 1 rates each training item of a user High, Medium or Low. Step 2 flags
  noisy interactions among the Low items. Steps 3 and 4 pick a similar user and
  a new item of interest.

The result used by the experiments is `data/<dataset>/llard/edge_scores.csv`:
one row per training interaction with its CoT tier and the cosine between the
user's and the item's preference embeddings.

No model weights are shipped. The generator `Qwen/Qwen3.6-35B-A3B-FP8` and the
embedder `Qwen/Qwen3-Embedding-8B` are downloaded from Hugging Face by vLLM and
`transformers` on first use.

## Files

| File | Role |
|---|---|
| `prepare.py` | LLaRD-format inputs from `data/<dataset>/{train,valid,test}.csv`, `item_stats.csv` and the raw item text |
| `gen_preference.py` | stages `item_profile`, `user_profile`, `item_keywords`, `user_keywords`, `export` |
| `embed.py` | Qwen3-Embedding-8B vectors of profile + keywords (offline vLLM, up to 2 visible GPUs) |
| `gen_relation.py` | CoT stages `step1` to `step4`, then `export` (writes `edge_scores.csv`) |
| `llm_client.py` | the only module that sends requests; resumable cache, retries, server-side JSON schemas |
| `common.py` | model names, served model name (`llard-gen`), dataset settings, paths |
| `teacher_scores.py` | scores of the baseline LightGCN checkpoint, used by the LLaRD+GCN edits |
| `build_knowledge.sh` | runs the whole pipeline for one dataset |
| `prompts/adapted/` | the prompts actually sent (see [Prompts](#prompts)) |

## Inputs

1. The prepared benchmark split `data/<dataset>/` (`train.csv`, `valid.csv`,
   `test.csv`, `item_stats.csv`), built with `src/prepare_data.py` or
   `src/prepare_presplit.py` (see the top-level README).
2. Raw item text:
   - MovieLens-1M (`ml1m`): `data/raw/ml-1m/movies.dat` (titles and genres) and
     `data/raw/ml-1m/users.dat` (written to `demographics.csv` only, see below).
   - Amazon Reviews 2023 (`amazon_video_games`, `amazon_cds_and_vinyl`,
     `amazon_baby_products`): the item metadata `meta_<Category>.jsonl.gz`
     (`meta_Video_Games`, `meta_CDs_and_Vinyl`, `meta_Baby_Products`) from
     [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), placed in
     `data/raw/amazon/` or in a folder given by `LLARD_AMAZON_META_DIR`.

## Outputs

Everything for a dataset is written under `data/<dataset>/llard/`:

```
user_map.csv  item_map.csv                  string id <-> contiguous int id
traindata.npy valdata.npy testdata.npy      LLaRD format, {uid: [iid, ...]}
items.jsonl   train_seq.csv                 item text and time-ordered history used in prompts
demographics.csv                            ML-1M only, not read by any prompt by default
prf_k/usr_prf.pkl  prf_k/itm_prf.pkl        preference knowledge (profile, reasoning, keywords)
prf_k/usr_emb_np.pkl prf_k/itm_emb_np.pkl   Qwen3-Embedding vectors of that knowledge
rel_k/uu_data.npy  rel_k/aug_traindata.npy  relation knowledge, LLaRD format
edge_scores.csv                             per training edge: CoT label, noise flag, tier, cosine
cache/<stage>.jsonl                         every raw request and response
failures.jsonl  cot_traces.jsonl  stats/<stage>.json
logs/vllm_*.log                             server logs written by build_knowledge.sh
teacher_s<seed>/                            output of teacher_scores.py (see below)
```

`edge_scores.csv` columns: `user_id, item_id, uid, iid, label, noise, tier, cos`.
`tier` is the removal priority, lowest first: 0 noise (flagged in Step 2),
1 Low, 2 Medium, 3 unrated (outside the Step 1 window), 4 High.

## Running

Requirements on top of the main environment: `vllm`, `openai` (Python client),
`transformers` (tokenizer for exact truncation) and `curl`. The scripts were
written against vLLM 0.32; serve flags may differ in other versions.

```bash
bash llard/build_knowledge.sh ml1m
bash llard/build_knowledge.sh amazon_video_games
SKIP_RELATION_STEPS34=1 bash llard/build_knowledge.sh amazon_cds_and_vinyl
SKIP_RELATION_STEPS34=1 bash llard/build_knowledge.sh amazon_baby_products
```

The script runs from the repository root and does the following:

1. `prepare.py` (skipped if `items.jsonl` already exists).
2. Starts one vLLM server on the visible GPU, runs `gen_preference.py` (all
   stages), stops the server.
3. `embed.py` with the GPU free. It is skipped when the embeddings are newer
   than the exported profiles.
4. Starts the server again, runs `gen_relation.py --stages step1 step2 step3 step4`
   (or `step1 step2` with `SKIP_RELATION_STEPS34=1`), stops the server.
5. `gen_relation.py --stages export`, without a server.

The server is started as

```bash
vllm serve "$LLM_MODEL" --served-model-name llard-gen --host 127.0.0.1 --port "$PORT" \
    --tensor-parallel-size 1 --max-model-len 32768 --gpu-memory-utilization 0.90 \
    --enable-prefix-caching --language-model-only --seed 42
```

and the clients find it through `LLARD_LLM_URLS=http://127.0.0.1:$PORT/v1`. The
server is stopped on exit, including on errors and Ctrl-C.

Every LLM stage resumes from `cache/<stage>.jsonl`: a request with a valid
cached answer is not sent again. After an interruption, rerun the same command.

| Variable | Default | Meaning |
|---|---|---|
| `PYTHON` | `python` | interpreter |
| `VLLM` | `vllm` | vLLM command |
| `LLM_MODEL` | `Qwen/Qwen3.6-35B-A3B-FP8` | generator (Hugging Face name or local path) |
| `EMBED_MODEL` | `Qwen/Qwen3-Embedding-8B` | embedder |
| `PORT` | `8000` | port of the local server |
| `GPU_MEM_UTIL` | `0.90` | `--gpu-memory-utilization` |
| `VLLM_ARGS` | empty | extra arguments for `vllm serve` |
| `READY_TIMEOUT` | `3600` | seconds to wait for the server |
| `LIMIT` | unset | smoke test: first N users only (`--limit N`), written to `data/<dataset>/llard_smoke/` |
| `SKIP_RELATION_STEPS34` | `0` | `1` runs CoT Steps 1 and 2 only |
| `LLARD_LLM_URLS` | unset | use already running servers (comma separated) and start none; they must serve the generator as `llard-gen` |
| `LLARD_AMAZON_META_DIR` | `data/raw/amazon` | folder of the Amazon metadata files |

`edge_scores.csv` depends only on Steps 1 and 2 and on the embeddings. Steps 3
and 4 add `E_collab` and `E_interest` to `rel_k/`, which only the original LLaRD
model would read.

### Hardware

- Generator: one GPU with 80 GB memory for the FP8 model with a 32,768-token
  context (tensor parallel size 1). Several servers can share the work: start
  one per GPU yourself and pass them all in `LLARD_LLM_URLS`; requests are
  split over them by entity id. `build_knowledge.sh` does not stop servers it
  did not start, so make sure `embed.py` still finds a free GPU.
- Embedder: runs after the generator is stopped, on the same GPU (up to 2
  visible GPUs are used if available).

## How the methods use the knowledge

All methods live in `src/interventions/`. The edit budget is 5 % of the
training interactions (`--budget_frac 0.05` in `scripts/run_benchmark.sh`).

- `llard_head_drop`: considers only interactions with a head item (the fixed
  split in `item_stats.csv`) and removes them in the order
  tier noise < Low < Medium < unrated < High, then ascending cosine, until the
  budget is reached. Every user keeps at least one interaction (`--min_keep 1`).
  Tail interactions are never removed.
- `head_random_drop`: the control. Same candidates, same budget and same
  `min_keep`, chosen uniformly at random.
- LLaRD+GCN edits (`consensus_drop`, `teacher_tail_add`, `consensus_swap`):
  read `tier` and `cos` from `edge_scores.csv` together with the teacher scores
  below. A head interaction is removed only if the LLM flagged it as noise and
  the teacher ranks it in the lower half of the user's training items. Tail
  items proposed by the teacher are vetoed when they have an LLM profile and
  their cosine to the user is below the user's median over their training items. `gcn_drop` and `gcn_swap` are the same edits
  without the LLM conditions.

### Teacher scores

After the unchanged-data LightGCN baseline of a seed exists at
`runs/<dataset>/baseline-0-LightGCN-s<seed>`:

```bash
python llard/teacher_scores.py --dataset <dataset> --seed <seed>   # optional: --device cuda, --run <dir>
```

This writes `data/<dataset>/llard/teacher_s<seed>/edge_pct.csv` (per training
interaction, the teacher's percentile among the user's own items),
`tail_cands.csv` (per user, the teacher's top 30 tail items not in train,
valid or test, with their LLaRD cosine) and `stats.json`. It needs the
preference embeddings from `embed.py`. `scripts/run_benchmark.sh` runs this
step automatically.

## Sensitive attributes

MovieLens-1M gender, age and occupation are read from `users.dat` by
`prepare.py` and stored only in `demographics.csv`, for group analysis. No
prompt reads this file unless `gen_preference.py --use_sensitive_attrs` is
passed (off by default, and `build_knowledge.sh` never passes it). The ZIP code
is not stored. The cache key of a user profile does not include this flag, so a
run with `--use_sensitive_attrs` should use its own knowledge folder
(`LLARD_KDIR=<name>`) to avoid mixing answers with a default run.

## Prompts

The original prompts come from the official LLaRD release and from
[RLMRec](https://github.com/HKUDS/RLMRec). Only the adapted versions are kept
in `prompts/adapted/`. `{DOMAIN}`, `{DOMAIN_PLURAL}`, `{VERB}` and
`{VERB_UPPER}` are filled per dataset from `common.py` (for example "movie" and
"watched" for ML-1M, "baby product" and "purchased" for Baby Products).

## Deviations from LLaRD

- **Models.** Generator `Qwen/Qwen3.6-35B-A3B-FP8` in non-thinking mode
  (temperature 0.7, top_p 0.8, top_k 20) instead of qwen-long. The same
  generator is used for the LLMRec augmentation. Embeddings from
  `Qwen/Qwen3-Embedding-8B` (4096-d, last-token pooling, L2-normalised) instead
  of 1536-d OpenAI ada-002.
- **Splits.** The benchmark splits are used as they are: ML-1M per-user
  temporal 80/10/10 after 5-core filtering, Amazon Reviews 2023 5-core
  leave-last-out. LLaRD's 3:1:1 split and rating filter are not applied.
- **Text.** ML-1M item text is title (year) and genres. The user text is the
  user's training titles with their item profiles, and the explicit rating in
  the review slot. Amazon has no review text here; item text is title,
  category path and description (bullet features when the description is
  empty), cut at 1,500 characters.
- **Sensitive attributes.** Kept in `demographics.csv` only and never in
  prompts unless `--use_sensitive_attrs` is passed.
- **Profile and keyword prompts.** Profiles use RLMRec's Amazon prompts with
  the domain swapped. The user keyword prompt is the released item keyword
  prompt with item replaced by user.
- **CoT.** The four steps are four turns of one conversation per user, run
  stage-wise (Step 1 for all users, then Step 2, ...). Step 2 returns every
  noisy item among the Low items. Steps 3 and 4 pick at most 1 user and 1 item.
- **Truncation.** Histories are cut most-recent-first with exact token counts:
  user profile prompt at most 16,000 tokens; Step 1 at most 200 items and
  20,000 tokens; Step 2 at most 100 Low items.
- **Step 3/4 candidates.** Sampled uniformly (with a fixed per-user seed) down
  to K = 30.
- **Output format.** JSON schemas are enforced by the server. The Step 1 schema
  lists exactly the item ids shown. Ids outside the shown candidates are
  dropped and counted (`stats/relation.json`).
- **Use.** The knowledge drives data cleaning. The LLaRD denoising model
  (Gumbel mask, information bottleneck) is not used.
- **Coverage.** On CDs and Vinyl and on Baby Products the CoT stops after
  Step 2. This does not change `edge_scores.csv`.
