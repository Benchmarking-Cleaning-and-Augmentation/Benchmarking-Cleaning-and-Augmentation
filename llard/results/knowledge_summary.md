# Knowledge generation summary

## ml1m

| stage | jobs | ok | failed | retried | prompt tok | gen tok | wall (min) | gen tok/s | total tok/s | truncation | hallucination |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| item_profile | 3416 | 3416 | 0 | 2 | 1,138,520 | 375,451 | 1.6 | 4020 | 16210 |  |  |
| user_profile | 6040 | 6040 | 2 | 230 | 43,507,869 | 3,998,965 | 18.3 | 3648 | 43334 | 12.70% |  |
| item_keywords | 3416 | 3416 | 0 | 0 | 1,064,892 | 71,239 | 0.5 | 2383 | 37998 |  |  |
| user_keywords | 6040 | 6040 | 0 | 0 | 2,347,892 | 232,793 | 1.6 | 2498 | 27690 |  |  |

Embedding: `Qwen/Qwen3-Embedding-8B`, dim 4096, 6040 users + 3416 items on 2 GPU(s), 1.2 min.

Relation knowledge: E_noise 97,374 (12.18% of training edges), E_collab 6,029, E_interest 6,017; Step 1 labels {'Low': 382192, 'unrated': 215723, 'High': 119239, 'Medium': 82567}.

## amazon_video_games

| stage | jobs | ok | failed | retried | prompt tok | gen tok | wall (min) | gen tok/s | total tok/s | truncation | hallucination |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| item_profile | 25612 | 25612 | 0 | 0 | 13,544,827 | 6,351,139 | 32.5 | 3255 | 10197 |  |  |
| user_profile | 94762 | 94762 | 0 | 36 | 128,000,327 | 28,616,458 | 131.2 | 3635 | 19896 | 0.07% |  |
| item_keywords | 25612 | 25612 | 0 | 0 | 10,500,552 | 904,459 | 5.1 | 2971 | 37467 |  |  |
| user_keywords | 94762 | 94762 | 0 | 0 | 35,482,715 | 3,480,278 | 21.8 | 2655 | 29727 |  |  |

Embedding: `Qwen/Qwen3-Embedding-8B`, dim 4096, 94762 users + 25612 items on 2 GPU(s), 8.0 min.

Relation knowledge: E_noise 130,397 (20.86% of training edges), E_collab 94,600, E_interest 94,253; Step 1 labels {'High': 352904, 'Low': 151450, 'Medium': 119715, 'unrated': 993}.

## amazon_cds_and_vinyl

| stage | jobs | ok | failed | retried | prompt tok | gen tok | wall (min) | gen tok/s | total tok/s | truncation | hallucination |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

Embedding: `Qwen/Qwen3-Embedding-8B`, dim 4096, 123876 users + 89370 items on 1 GPU(s), 13.0 min.

Relation knowledge: E_noise 237,825 (18.22% of training edges), E_collab 0, E_interest 0; Step 1 labels {'High': 695678, 'Low': 302511, 'Medium': 270637, 'unrated': 36186}.

## amazon_baby_products

| stage | jobs | ok | failed | retried | prompt tok | gen tok | wall (min) | gen tok/s | total tok/s | truncation | hallucination |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

Embedding: `Qwen/Qwen3-Embedding-8B`, dim 4096, 150777 users + 36013 items on 1 GPU(s), 11.0 min.

Relation knowledge: E_noise 120,165 (12.79% of training edges), E_collab 0, E_interest 0; Step 1 labels {'High': 567783, 'Medium': 227259, 'Low': 143207, 'unrated': 1280}.
