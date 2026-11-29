# CDS & Vinyl × HSD × LightGCN — seed 2

Completed and verified. Every Release asset was downloaded from GitHub and its SHA-256 matched the local original.

## Final test @20

| Metric | Value |
|---|---:|
| recall@20 | 0.07087732894184508 |
| ndcg@20 | 0.03143945089281983 |
| arp@20 | 99.66021707191062 |
| aplt@20 | 0.12099922503148311 |
| tail_recall@20 | 0.018937752744078568 |
| tail_recall_support@20 | 55392.0 |
| gini@20 | 0.8827649930175043 |
| coverage@20 | 0.653910708291373 |

All K=10,20,50 metrics retain the original CSV bytes and decimal precision in [metrics.csv](metrics.csv). Best epoch index: **191** (0-based); validation NDCG@20: **0.0422**.

## Data and seeds

Actual deletion: **65,251 / 1,305,012 = 5.000030651059%**, requested 5% (integer budget). Train rows: 1,305,012 → 1,239,761. HSD preprocessing seed **1**; LightGCN training seed **2**. The uploaded HSD edit is reused via `src/interventions/hsd.py --reuse_from` with `--seed 1`; backbone seeds 1,2,3 share the same edited train. SHA-256: `c75013c5858f2c9e9bba8d0259b4d20b734352a51442ed85dd1847e09cd0eb3f`.

HSD filtering model: GRU4Rec, as described by the prepared manifest; its model weights were not included in the two-file prepared archive and are **unavailable/unverified**. `weights.json` describes the distinct LightGCN recommendation backbone weights used for Top-50. Original manifests are preserved without rewriting seed fields; explicit seed semantics are in edited-train-sha256.json.

## Execution

Training logged: 229345.08 s; validation logged: 130903.24 s; sum: 360248.32 s. Final evaluator stage: 60.05168852501083 s. Wall clock including interruptions: 360597.112603 s. Recommendation generation succeeded for 123,876 users × 50 = 6,193,800 rows; export-only duration was not separately measured. Timing excludes any claim that HSD preprocessing was trained in this run: this run copied the uploaded edit.

Settings: config/lightgcn.yaml; CPU; embedding 64; layers 2; reg_weight 1e-4; learning rate 0.001; train batch 2048; eval batch 4096; max epochs 300; stopping_step 10; validation every epoch using NDCG@20; full-sort; Top-50; final evaluate.py K=10,20,50. Equal rounded best scores reset early stopping; stopping occurs after counter >10.

Code: uploaded `Benchmarking-Cleaning-and-Augmentation-yeji-hsd (1).zip`, not a verified Git revision. See source.json for actual file hashes and reproduction.zip for source/config/runtime wrappers. HSD upstream commit in manifest: `9c146a0829bdde98fcca7b3076fef40a00690580`. Effective RecBole configuration is in the Release payload. Seed 1 had interrupted training and RNG/data-loader recovery; seed 2 uses two CPU threads and has no recorded restarts. CPU thread/runtime differences are retained and may affect floating-point results.

## Release

Intended tag: `hsd-amazon_cds_and_vinyl-lightgcn-s2`. Files: lightgcn-best.pth, topk.csv.gz, train_edited.csv.gz, lightgcn.yaml, effective-config.json, reproduction.zip, provenance JSON/CSV, and SHA256SUMS.json. Release links and download verification are recorded below and in release-assets.json.

- [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-amazon_cds_and_vinyl-lightgcn-s2)
- [data-sha256.json](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-lightgcn-s2/data-sha256.json)
- [edited-train-sha256.json](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-lightgcn-s2/edited-train-sha256.json)
- [effective-config.json](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-lightgcn-s2/effective-config.json)
- [lightgcn-best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-lightgcn-s2/lightgcn-best.pth)
- [lightgcn.yaml](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-lightgcn-s2/lightgcn.yaml)
- [manifest.json](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-lightgcn-s2/manifest.json)
- [metrics.csv](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-lightgcn-s2/metrics.csv)
- [reproduction.zip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-lightgcn-s2/reproduction.zip)
- [SHA256SUMS.json](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-lightgcn-s2/SHA256SUMS.json)
- [topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-lightgcn-s2/topk.csv.gz)
- [training-status.json](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-lightgcn-s2/training-status.json)
- [train_edited.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-lightgcn-s2/train_edited.csv.gz)
