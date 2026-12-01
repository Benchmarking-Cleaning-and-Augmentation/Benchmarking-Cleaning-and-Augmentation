# CDS & Vinyl × HSD × LightGCN — three completed seeds

| Test metric @20 | Mean ± sample standard deviation (ddof=1) | n_seeds |
|---|---:|---:|
| recall@20 | 0.0693569914 ± 0.00132804103199 | 3 |
| ndcg@20 | 0.0311567397532 ± 0.000244843194616 | 3 |
| arp@20 | 96.4659967763 ± 2.83568694208 | 3 |
| aplt@20 | 0.126217615465 ± 0.00514450879056 | 3 |
| tail_recall@20 | 0.0191303196611 ± 0.000618655172038 | 3 |
| tail_recall_support@20 | 55392 ± 0 | 3 |
| gini@20 | 0.874356182151 ± 0.00847227828981 | 3 |
| coverage@20 | 0.678232814889 ± 0.0244045763207 | 3 |

[seed 1](seed_1/) · [seed 2](seed_2/) · [seed 3](seed_3/)

All use the identical uploaded HSD seed1 edit and original splits, CPU, LightGCN 64 dimensions / 2 layers, batch2048/eval4096, max300 epochs, stopping_step10, every-epoch validation, Top50 and final K10/20/50. Training seeds differ. Seed1 had interruptions and initial RNG data-loader replay; seed2/3 save RNG from the outset and use two CPU threads. These runtime and recovery differences are retained in individual records. Original CSV precision is preserved in metrics_by_seed.csv.
