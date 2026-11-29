# ML-1M × HSD × SASRec

All three backbone seeds completed training, Top-50 and final K=10/20/50 evaluation. n_seeds=3; sample standard deviation ddof=1.

| Test @20 | Mean ± sample SD |
|---|---:|
| recall | 0.2708536651 ± 0.0024944451 |
| ndcg | 0.2348915126 ± 0.0021641855 |
| arp | 620.6646440397 ± 2.4500629358 |
| aplt | 0.3849144592 ± 0.0032125214 |
| tail_recall | 0.1692142956 ± 0.0019982392 |
| gini | 0.6583781733 ± 0.0044941171 |
| coverage | 0.8074746292 ± 0.0067668768 |

[seed 1](seed_1/README.md) · [seed 2](seed_2/README.md) · [seed 3](seed_3/README.md)

Comparability: identical original splits, item_stats, HSD seed-1 edit, SASRec YAML and evaluation code. Backbone seed varies. Seed 1 resumed without initial RNG state; seeds 2/3 restored RNG on resume. Seed 1 used 4 CPU threads (run_training.py and continue_experiment.py); seeds 2/3 used 2 threads and ran concurrently. The aggregate is descriptive of these recovered runs, not three uninterrupted trajectories. HSD was not rerun per backbone seed.

Existing A–L and HSD/BPR folder formats were inspected; see [format-reference.json](format-reference.json). All three seed Releases were published; all 15 attachments were downloaded again and matched their local SHA-256 and byte size. Each seed README and weights.json contains verified download links. Other dataset/backbone conditions are unverified in this chat environment; no active training process was observed.
