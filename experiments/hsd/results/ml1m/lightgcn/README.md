# ML-1M × HSD × LightGCN — three completed backbone seeds

All seeds passed training, top-50 export, final test K=10/20/50 evaluation, checkpoint identity checks, byte-identical checkpoint recommendation re-export and metric recomputation. **n_seeds=3**.

| Test @20 metric | Mean ± sample standard deviation (ddof=1) | n_seeds |
|---|---:|---:|
| recall | 0.099179 ± 0.000612 | 3 |
| ndcg | 0.078456 ± 0.000670 | 3 |
| arp | 1069.867834 ± 25.355436 | 3 |
| aplt | 0.143300 ± 0.013160 | 3 |
| tail_recall | 0.028320 ± 0.001772 | 3 |
| gini | 0.836741 ± 0.010856 | 3 |
| coverage | 0.636319 ± 0.034385 | 3 |

Seed results: [seed 1](seed_1/README.md), [seed 2](seed_2/README.md), [seed 3](seed_3/README.md).

[metrics_by_seed.csv](metrics_by_seed.csv) preserves per-seed metric strings. [metrics_summary.csv](metrics_summary.csv) contains means and sample standard deviations for all seven test metrics at K=10,20,50. Support counts remain in per-seed files. [comparability.json](comparability.json) records the comparison checks.

**Seed scope:** HSD generation seed is fixed at 1; LightGCN training seeds are 1,2,3. All use identical edited-train SHA-256 `9c722bbae08521ebf9644a76aea599a52f00b012d74b477875fff0e930db7bd8`, original splits, item popularity, model YAML and evaluation code. These summaries describe backbone-seed variation conditional on one HSD edit, not three independently generated HSD cleanings. Original metric `seed` means HSD seed; use `backbone_seed` to select a result. Original split metadata seed 0 is unchanged.

Observed training epochs and durations differ due to validation-based early stopping. HSD cleaning-model weights are unavailable; the three retained checkpoints are downstream LightGCN recommendation weights.

A–L layouts were reviewed on `yeji` at `4e974b5b63475dcbdb15226a7267b09a5c01baeb`. See repository-format-review.json. No other dataset/backbone condition was executed or evidenced in this chat; other-conditions-status.json separates user-reported global progress from local evidence. All 12 seed-specific Release assets have been uploaded, independently re-downloaded and SHA-256 verified. See publication-verification.json for the recorded Release URLs and checks. HSD cleaning-model weights remain unavailable.

## Seed Releases

- [LightGCN seed 1](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-ml1m-lightgcn-s1)
- [LightGCN seed 2](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-ml1m-lightgcn-s2)
- [LightGCN seed 3](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-ml1m-lightgcn-s3)
