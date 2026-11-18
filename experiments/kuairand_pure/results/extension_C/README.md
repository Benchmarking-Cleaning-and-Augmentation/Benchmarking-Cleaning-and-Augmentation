# KuaiRand-Pure session C — extra training seeds (extension, outside the protocol lock)

random_add × BPR / LightGCN, training seeds **2 and 3**. These 4 runs are **not** part of the 18 locked
pure-v1 runs (the audit does not read this directory); seed 1 stays the locked result in `../session_C/`.

## What varies between seeds
* Same locked inputs, config and protocol-lock hash as seed 1 (see `lock_sha256` / `config_sha256` /
  `edited_train_sha256` in each `*.metrics.csv`, identical to seed 1).
* **Only the training seed changes.** The random_add edit set is the locked seed-1 edit (identical
  `edited_train_sha256`), so differences measure model init / negative-sampling noise, not edit noise.
  (The Baby Products extra seeds vary the edit seed as well as the backbone seed — do not compare the two
  variance estimates directly.)
* `code_commit` in the extension manifests differs from seed 1 only because the extension runner was added
  after the lock; `locked_code_commit` and all implementation hashes are the same.
* The manifest seed is the requested seed; the runner's printed `seed=1` on COMPLETED lines is cosmetic.

## Results (`summary_seeds.csv`, reproduce with `python3 summarize.py`)
| model | seed | best/trained epochs | valid GAUC | std-test GAUC | rand-test GAUC | std-test AUC | rand-test AUC |
|---|---|---|---|---|---|---|---|
| BPR | 1 (locked) | 40 / 65 | 0.5829 | 0.5740 | 0.6132 | 0.6150 | 0.5849 |
| BPR | 2 | 65 / 90 | 0.5849 | 0.5751 | 0.6105 | 0.6146 | 0.5816 |
| BPR | 3 | 65 / 90 | 0.5862 | 0.5745 | 0.6104 | 0.6145 | 0.5810 |
| BPR | mean ± std | | 0.5847 ± 0.0017 | 0.5745 ± 0.0006 | 0.6114 ± 0.0016 | 0.6147 ± 0.0003 | 0.5825 ± 0.0021 |
| LightGCN | 1 (locked) | 165 / 190 | 0.5847 | 0.5736 | 0.6024 | 0.6161 | 0.5893 |
| LightGCN | 2 | 10 / 35 | 0.5784 | 0.5722 | 0.6048 | 0.6140 | 0.5934 |
| LightGCN | 3 | 185 / 210 | 0.5835 | 0.5741 | 0.6011 | 0.6160 | 0.5888 |
| LightGCN | mean ± std | | 0.5822 ± 0.0034 | 0.5733 ± 0.0010 | 0.6028 ± 0.0018 | 0.6154 ± 0.0012 | 0.5905 ± 0.0025 |

(std is the sample std, n−1, over 3 seeds.)

## Caveats
* n = 3 per model: the std is a rough noise scale, not a confidence interval.
* LightGCN seed 2 early-stopped at epoch 35 (best epoch 10, valid GAUC 0.5784 — the lowest of the three)
  because validation GAUC is noisy under `stopping_step=4`; seeds 1 and 3 ran 190–210 epochs. Seed-to-seed
  differences in LightGCN, especially valid GAUC, partly reflect where early stopping fired.
* Model selection is unchanged (strict GAUC improvement on the standard-valid split); nothing was tuned on test.
* Weights are not uploaded to Git (`weights` fields in manifests point to local checkpoints only).
