# ML-1M × HSD × LightGCN — backbone seed 3

## Verified result

Training, recommendation export and final test evaluation all succeeded. This is an existing completed run; no retraining was performed for this upload. The original CSV, manifest, logs, checkpoint configuration, checkpoint epoch and validation score agree. Re-exporting top-50 from the saved checkpoint produced a **byte-identical** topk.csv; recomputed test metrics match all stored K=10,20,50 metrics.

| Test metric | @20 |
|---|---:|
| recall | 0.0992144470270137 |
| ndcg | 0.0778688633456525 |
| arp | 1041.235488410596 |
| aplt | 0.1580546357615894 |
| gini | 0.8245102274842191 |
| coverage | 0.6744730679156908 |
| tail_recall | 0.0298845213457067 |

Full original-precision K=10/20/50 values: [metrics.csv](metrics.csv). Numeric text was preserved without rounding; [metrics.original.csv](metrics.original.csv) is the original CSV byte-for-byte.

## Seeds and HSD provenance

- HSD cleaning-data generation seed: **1**. LightGCN training seed: **3**.
- The original metrics `seed` column and manifest `seed` refer to **the intervention seed 1**. `hsd_seed` and `backbone_seed` in metrics.csv remove ambiguity; `seed_3` in this folder refers to the backbone seed.
- The attached `hsd_prepared_ml1m.zip` was reused via `src/interventions/hsd.py --reuse_from ... --seed 1 --budget_frac 0.05` into a separate run folder. HSD was not retrained here.
- All three backbone seeds share the exact edited training file SHA-256: `9c722bbae08521ebf9644a76aea599a52f00b012d74b477875fff0e930db7bd8`.
- Requested deletion: 5%; actual **39,986 / 799,721 = 4.999993747819552068783988416%**. Train rows: **799,721 → 759,735**; no additions.
- Supplied HSD metadata: official fixed-budget variant, upstream commit `9c146a0829bdde98fcca7b3076fef40a00690580`, GRU4Rec submodel, 8 epochs, batch 256, max_len 200, CPU.
- **HSD cleaning-model weights: unavailable**. The prepared ZIP contains only edited train and manifest. [weights.json](weights.json) lists the **downstream LightGCN backbone checkpoint**, not HSD model weights.

## Model selection and actual configuration

- Completed training epochs: **151**; best checkpoint epoch: **139 (zero-based)**; best validation **NDCG@20 = 0.0953**.
- CPU, four OMP/MKL/OpenBLAS threads, embedding 64, 2 LightGCN layers, reg_weight 0.0001, Adam learning rate 0.001, weight_decay 0, train batch 2048, eval batch 4096; configured max epochs 300, stopping_step 10, evaluation every epoch, reproducibility enabled.
- Full-catalog validation NDCG@20 selects the checkpoint; top-50 exported for 6,040 users (302,000 rows), then the benchmark evaluator computes test K=10,20,50 against fixed original popularity and catalog statistics.
- `benchmark_filename=[train,valid,test]` uses the supplied fixed splits; no random re-splitting occurs. The nested RecBole `eval_args.split` default is unused on this benchmark-file path. Original preprocessing metadata records temporal split seed 0; this is distinct from HSD and backbone seeds.
- RecBole's saved `use_gpu=true` default coexists with **device=cpu**, CPU checkpoint tensors and a CPU-only PyTorch runtime. Actual execution used CPU.
- Exact saved settings: [effective-config.json](effective-config.json); environment: [environment.json](environment.json); commands and exit codes: [execution-timing.json](execution-timing.json).

## Wall-clock runtime

| Stage | Seconds |
|---|---:|
| HSD prepared-result reuse and contract checks | 3.2769299920037156 |
| LightGCN training **plus top-50 export** | 9394.570485205004 |
| Final evaluation | 1.0575710210032412 |
| Complete pipeline | 9398.913465116995 |

Training-only and recommendation-export-only durations were not separately timed. HSD model fitting time is unknown because prepared results were supplied. Environment installation and this upload audit are excluded.

## Input and execution-source identity

[data-meta.json](data-meta.json), [data-sha256.json](data-sha256.json), [edited-train-sha256.json](edited-train-sha256.json) identify the actual inputs. Original dataset and executed code remain unchanged.

Executed source: user attachment `Benchmarking-Cleaning-and-Augmentation-yeji-hsd (1).zip`, SHA-256 `e06f984562f09216cbd8b8d02eb6e7b1b2d8d1309290559244bf7267ba0676df`. This was an uploaded ZIP; its original Git commit is **unverified**. Compared with `yeji` at `4e974b5b63475dcbdb15226a7267b09a5c01baeb`: run_backbone.py, evaluate.py, metrics.py and lightgcn.yaml are byte-identical; src/interventions/hsd.py is not present in that branch. See provenance/repository-format-and-code-comparison.json. Exact source archive and configuration are included in the reproduction release asset. [code-provenance.json](code-provenance.json) records code hashes.

## Release assets and publication

Tag: `hsd-ml1m-lightgcn-s3`. All four Release assets were uploaded and independently re-downloaded; sizes, SHA-256 hashes and gzip contents match the local originals. [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-ml1m-lightgcn-s3).

- Actual top-50 checkpoint: `LightGCN-Nov-17-2026_15-44-00.pth` (9694803 bytes), SHA-256 `130addab4ca7b4958daef4a328edc852ff1c4d5224f8ef8f4e286947af9d8d9e`.
- `topk.csv.gz`: full top-50 export; `train_edited.csv.gz`: actual HSD edited train; `reproduction.zip`: exact executed source, frozen YAML, saved effective configuration, environment and reproduction commands.
- [weights.json](weights.json) is a JSON array; [release-assets.json](release-assets.json) records local asset hashes. Re-download verification is complete; verification/release-download-verification.json contains the asset IDs, URLs and hashes.
- Existing A–L result folders were inspected at `4e974b5b63475dcbdb15226a7267b09a5c01baeb`. Their common logs/, manifests/, provenance/ layout, metadata files and weights-array format were adopted, with root manifest.json retained as requested. Existing asset names and hashes are checked before upload; differing assets are never overwritten silently.

## Download links

- [LightGCN-Nov-17-2026_15-44-00.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-lightgcn-s3/LightGCN-Nov-17-2026_15-44-00.pth) — 9694803 bytes; SHA-256 `130addab4ca7b4958daef4a328edc852ff1c4d5224f8ef8f4e286947af9d8d9e`; re-download verified.
- [reproduction.zip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-lightgcn-s3/reproduction.zip) — 219845 bytes; SHA-256 `34bcac3be5f000951e11e5ed801d070a8b2a371d6c4581d42167ee585676a08a`; re-download verified.
- [topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-lightgcn-s3/topk.csv.gz) — 1269405 bytes; SHA-256 `dd8a6f0397aadeb522fa8317f82ea60dcb333da56c756921d2eda758079a79fc`; re-download verified.
- [train_edited.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-lightgcn-s3/train_edited.csv.gz) — 3932242 bytes; SHA-256 `9cd59f4b210f92c6268d113fbdfa47deb117011dc1099891a9f6110cd9eb02b6`; re-download verified.
