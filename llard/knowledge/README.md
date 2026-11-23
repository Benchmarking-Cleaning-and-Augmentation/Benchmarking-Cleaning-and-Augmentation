# LLaRD knowledge: per-interaction LLM scores for the four datasets

These files are the output of the LLaRD knowledge pipeline in `llard/`
(Qwen3.6-35B-A3B-FP8 for the profiles and the chain-of-thought ratings,
Qwen3-Embedding-8B for the preference embeddings). See `llard/README.md` for
how they were generated and `llard/docs/deviations.md` for what differs from
the LLaRD paper. With these files you can run `llard_head_drop` and
`head_random_drop` without running any LLM.

| Folder | Training interactions | LLM-flagged noise | File size (gz) |
| --- | --- | --- | --- |
| `ml1m/` | 799,721 | 97,374 | 6.2 MB |
| `amazon_video_games/` | 625,062 | 130,397 | 12 MB |
| `amazon_cds_and_vinyl/` | 1,305,012 | 237,825 | 23 MB |
| `amazon_baby_products/` | 939,529 | 120,165 | 19 MB |

## Format

`edge_scores.csv.gz` has one row per interaction of the team's fixed
`data/<dataset>/train.csv` (same user and item ids). Columns:

| Column | Meaning |
| --- | --- |
| `user_id`, `item_id` | team ids, read them as strings (Amazon ASINs have leading zeros) |
| `uid`, `iid` | LLaRD's internal integer ids |
| `label` | CoT Step 1 rating of the item for the user: `High`, `Medium`, `Low`. Empty when the item was outside the Step 1 window (older than the 200 most recent items or the token budget) |
| `noise` | 1 if CoT Step 2 flagged the interaction as noise among the user's Low items |
| `tier` | 0 noise, 1 Low, 2 Medium, 3 unrated, 4 High (the order `llard_head_drop` removes in) |
| `cos` | cosine between the user's and the item's preference-knowledge embeddings (profile and keywords) |

No prompt saw sensitive user attributes (ML-1M gender, age, occupation).

## Use

Copy a file to the place the intervention looks for it, or pass it directly:

```bash
mkdir -p data/ml1m/llard
cp llard/knowledge/ml1m/edge_scores.csv.gz data/ml1m/llard/
python src/interventions/llard_head_drop.py --data data/ml1m --out runs/test \
    --budget_frac 0.05 --seed 1 --knowledge data/ml1m/llard/edge_scores.csv.gz
```

`run_grid.py` reads `data/<dataset>/llard/edge_scores.csv`, so for the grid
unpack it there: `gunzip -c llard/knowledge/ml1m/edge_scores.csv.gz > data/ml1m/llard/edge_scores.csv`.

## Known limitation: items without an LLM profile

Some item profiles are the string "None": the LLM declined to write a profile
when the item text had no description (most ML-1M movies have only a title and
genres). Their keywords are also "None", and CoT Step 1 shows each history item
by its keywords only, so the LLM rated these items without knowing what they
are. They all share one embedding as well, so their `cos` carries no item
information.

| Dataset | Items with "None" profile | Train edges on them | High rate, None vs profiled | Noise rate, None vs profiled | Share of None in the head drop pool (head and noise) vs in all head edges |
| --- | --- | --- | --- | --- | --- |
| ML-1M | 80.9 % | 67.0 % | 7.7 % vs 45.7 % | 15.0 % vs 19.9 % | 54.4 % vs 60.5 % |
| Video Games | 9.8 % | 6.0 % | 7.8 % vs 59.6 % | 73.4 % vs 17.6 % | 16.3 % vs 4.4 % |
| CDs and Vinyl | 14.9 % | 10.3 % | 3.8 % vs 60.7 % | 63.8 % vs 13.6 % | 24.4 % vs 6.4 % |
| Baby Products | 1.4 % | 1.1 % | 5.1 % vs 61.2 % | 84.6 % vs 12.0 % | 7.5 % vs 1.1 % |

Rates are over rated edges (tier 3 excluded). On the three Amazon datasets the
LLM flags interactions with these items as noise far more often, so they are
over-represented among the interactions `llard_head_drop` removes. On ML-1M
they are rarely rated High and mostly end up Low. Regenerating these profiles
from the title and category would remove the problem. That has not been done,
so the files here are exactly the knowledge behind the reported results.
