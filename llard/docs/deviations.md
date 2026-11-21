# Deviations from the LLaRD paper and release

What differs from LLaRD (Wang et al., WWW 2025) and its official release, and why.
"Decided by Bonwoo" means it was asked and answered before the code was written.

## Models and serving

| # | Deviation | Reason |
| --- | --- | --- |
| 1 | Generator is **Qwen/Qwen3.6-35B-A3B-FP8** (commit `95a723d0`), not qwen-long as in the paper. Non-thinking mode, temperature 0.7 / top_p 0.8 / top_k 20. | Decided by Bonwoo: the same model as the team's LLM-based augmentation (LLMRec), so the LLM-based methods in the study share a generator. |
| 2 | One vLLM server per GPU (TP=1, data parallel); the client shards requests by `entity_id % n_servers`. Phase 8 runs as 1-GPU shard arrays (`cot_shard.sbatch`). | The FP8 MoE fits on one H100; the lab account caps GPUs, so stages start as soon as single GPUs free up. |
| 3 | Python 3.12 venvs (`envs/llm`, `envs/rec`) made with uv. vLLM 0.32.0 + torch 2.13 cu129 for generation; RecBole 1.2.1 + torch 2.8 cu128 for training. | No conda on the server. |
| 4 | Embeddings: Qwen3-Embedding-8B (commit `1d8ad4ca`), 4096-d, last-token pooling, L2-normalised, no query instruction. The release used 1536-d ada-002 vectors from RLMRec. | Open-weight model that runs on the same server. |

## Data

| # | Deviation | Reason |
| --- | --- | --- |
| 5 | The team's fixed splits are used as they are: ML-1M per-user temporal 80/10/10 after 5-core (`src/prepare_data.py`), Amazon Video Games **2023** 5-core leave-last-out as distributed. Not LLaRD's 3:1:1 split, no rating ≥ 3 filter. | Every condition in the study must be scored on the same valid/test files. |
| 6 | ML-1M has no descriptions or reviews. Item text = `title (year)` + genres; user text = each training movie's title + its LLM item profile + the user's explicit rating, in the slot RLMRec uses for the review. | No review text exists. |
| 7 | Video Games: no review text. Item text = title + category path + description (bullet features when the description is empty), cut at 1,500 characters. User text = title + item profile + rating. | Decided by Bonwoo ("리뷰 제외"). |
| 8 | Gender, age and occupation (ML-1M) are only in `data/ml1m/llard/demographics.csv`. No prompt contains them unless `gen_preference.py --use_sensitive_attrs` is passed (default off; recorded in `stats/user_profile.json`). | They are controlled variables of a bias study. |

## Knowledge generation

| # | Deviation | Reason |
| --- | --- | --- |
| 9 | Profiles are generated with RLMRec's amazon prompts with the domain swapped (book → movie / video game product, review → rating, plus a category field for items per Eq. 3). Diffs in `prompts/adapted/diffs/`. | The release has no profile prompts; it reused RLMRec's profiles. |
| 10 | User keyword condensation (S'_u) is the release's item keyword prompt with item → user. Item keywords use the release prompt verbatim. | The release ships no separate user keyword prompt. |
| 11 | The CoT runs as four turns of one conversation, stage-wise over users (paper Sec. 3.2): Step 2 returns **all** noisy items among the Low ones, with a reason each. The release prompt picks exactly one noise item per user. Steps 3 and 4 return at most 1 user / 1 item per user, as in the release. | The paper describes several noise items among the Low ones; the count is then data-driven. |
| 12 | Truncation, always most-recent-first and token-exact: user profile prompt ≤ 16,000 tokens; Step 1 shows ≤ 200 most recent items and ≤ 20,000 tokens including the reserved output, leaving room for Steps 2–4 within 32,768; Step 2 shows ≤ 100 Low items. Rates are logged in `stats/*.json`. | Context limit and cost. Older items that Step 1 never rated are "unrated". |
| 13 | Step 3 candidates: every user who interacted with one of the user's High items, uniformly sampled to K = 30 with a per-user seed. Step 4 candidates: items rated High by those K users, minus the user's training items, sampled to K = 30. | Paper Eq. for N^(2), N^(3), with K to bound prompt length. Uniform sampling so the cap does not favour popular neighbours. |
| 14 | JSON schemas are enforced by the server. Step 1's schema lists exactly the shown item ids, so it cannot hallucinate ids. Steps 2–4 return integers that are validated against the candidate list; invalid ids are dropped and counted. | Schema-constrained output with a measured hallucination rate. |

## How LLaRD is used: head drop instead of the LLaRD model

| # | Deviation | Reason |
| --- | --- | --- |
| 15 | The LLM knowledge is used for **data cleaning**, not as the training signal of the LLaRD model. LLaRD's denoising model (Gumbel mask + information bottleneck) is not part of this method. | The study compares cleaning and augmentation at a matched edit budget on the team's backbones (BPR / LightGCN / SASRec). |
| 16 | **`llard_head_drop`** removes exactly the budget (5 % of training interactions) **among head-item interactions only**, in order of tier (Step 2 noise < Low < Medium < unrated < High), then by ascending cosine between the user's and the item's preference-knowledge embeddings. Tail interactions are never removed; every user keeps ≥ 1 interaction. | Removing LLM noise over all items removed tail edges disproportionately (the low-cosine end is tail-heavy), which raises popularity bias. Restricting candidates to head items keeps the cleaning on the bias-reducing side. Decided by Bonwoo. |
| 17 | **`head_random_drop`** removes the same number of head-item interactions uniformly at random, with the same `min_keep`. | Cutting the head alone lowers popularity bias whatever the selection rule; the control isolates the effect of the LLM's choice. |
| 18 | Head = the team's fixed top 20 % of items by training count (`item_stats.csv`, `group == "head"`); nothing is recounted after cleaning. | The same split the team's metrics (APLT, tail recall) use. |
| 19 | On Amazon CDs and Vinyl and Amazon Baby Products the CoT stops after Step 2; Steps 3 and 4 are not run, so `rel_k/` there holds no E_collab or E_interest. | The head drop reads only the Step 1 ratings and the Step 2 noise flags. Steps 3 and 4 come later in the same conversation and cannot change them, so `edge_scores.csv` is the same either way and the GPU time goes to training. |
| 20 | Prompt domain nouns: "music album" (CDs and Vinyl) and "baby product" (Baby Products), verb "purchased". Item text and user text are built as for Video Games (#7). | Same prompts with the domain swapped, as for the first two datasets. |
| 21 | The LLM stages of the two new datasets run as 8 one-GPU shards each (`llm_shard.sbatch`), including the profile and keyword stages. A shard fails, and stops the chain, if more than 1 % of its requests still fail after a retry pass. | The account's GPU share changes with the number of active users; single-GPU shards start whenever one GPU is free. The check keeps a dead server from producing empty knowledge silently. |
