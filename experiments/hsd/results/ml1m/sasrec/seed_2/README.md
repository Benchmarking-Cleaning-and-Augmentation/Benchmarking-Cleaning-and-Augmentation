# ML-1M × HSD × SASRec — backbone seed 2

Status: training, Top-50 generation and final evaluation succeeded. GitHub Release upload and download SHA-256 verification succeeded. Existing A–L and HSD/BPR result formats were inspected; see [format reference](../format-reference.json).

## Test @20

| Metric | Value |
|---|---:|
| recall@20 | 0.2736963287843995 |
| ndcg@20 | 0.23737648588977447 |
| arp@20 | 622.6919950331127 |
| aplt@20 | 0.3812417218543046 |
| tail_recall@20 | 0.1704553750644219 |
| tail_recall_support@20 | 5079.0 |
| gini@20 | 0.6631808580966856 |
| coverage@20 | 0.8082552693208431 |

All K=10/20/50 metrics retain their original decimal strings in [metrics.csv](metrics.csv).

## Data and seeds

HSD cleaning seed **1**; backbone training seed **2**; original preprocessing seed **0**. The attached `hsd_prepared` output was copied using `src/interventions/hsd.py --reuse_from`, with `--seed 1 --budget_frac 0.05`. No HSD model was trained here. Cleaning model: GRU4Rec, upstream commit `9c146a0829bdde98fcca7b3076fef40a00690580`; its weights were not supplied and are unavailable. The provided `.pth` is the trained SASRec recommendation backbone, not the HSD cleaning model.

Train: **799721 → 759735**, **39986** full rows removed; actual fraction **0.049999937478195519**, actual percent **4.999993747819552%**. Seeds 1/2/3 share the same edited train SHA-256: `9c722bbae08521ebf9644a76aea599a52f00b012d74b477875fff0e930db7bd8`. Original split hashes are in [data-sha256.json](data-sha256.json).

## Training and evaluation

Best epoch **95 (zero based)**; validation NDCG@20 **0.1318**. CPU, original `config/sasrec.yaml`, max 300 epochs, stopping_step 10, learning rate 0.001, train/eval batch 2048/4096, CE loss with no negative sampling, hidden size 64, 2 layers, 2 heads, dropout 0.5, history length 50, recommendation Top-50. Final evaluator: `src/evaluate.py --ks 10 20 50` on original test.csv and original item_stats.csv. [Resolved checkpoint config](resolved-config.json) and [execution commands/timing](execution-record.json) preserve actual settings.

Recovery restored model, optimizer and Python/NumPy/PyTorch/dataloader RNG states. Two CPU threads; seeds 2 and 3 shared CPU resources concurrently.

Logged training **204104.43566007895 s**, validation **4523.527243879962 s**, sum **208627.96290395892 s**; HSD reuse **4.980838262010366 s**; final evaluation **1.3227216679952107 s**. Logged sums include repeated completed phases and exclude interrupted partial phases. Separate recommendation-generation duration is **unverified/not recorded**; do not infer it or add overlapping process wall times.

## Code provenance

Uploaded archive `Benchmarking-Cleaning-and-Augmentation-yeji-hsd (1).zip`; original source and YAML hashes match the preserved baseline. Benchmark Git commit is **unverified** (uploaded archive has no verified Git provenance; the uploaded source has no verified Git revision). Release reproduction.zip contains the source, actual configuration, frozen dependencies and recovery wrappers. Original `run_backbone.py` remained unchanged; wrappers added recovery/checkpoint instrumentation.

## Release files

Planned tag: `hsd-ml1m-sasrec-s2`. Release: https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-ml1m-sasrec-s2. [weights.json](weights.json) identifies the best SASRec checkpoint. Assets: `best-sasrec.pth`, `topk.csv.gz`, `train_edited.csv.gz`, `reproduction.zip`, `SHA256SUMS`. All five Release assets were downloaded again and matched the local SHA-256 and byte size. No pre-existing assets were overwritten.

Source archive SHA-256: `e06f984562f09216cbd8b8d02eb6e7b1b2d8d1309290559244bf7267ba0676df`. File hashes: [code-provenance.json](code-provenance.json). Original and verification logs: [logs/](logs/).

### Verified downloads

- [best-sasrec.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-sasrec-s2/best-sasrec.pth) — SHA-256 `a977b88b3d3fffd044476fa3353db3b9aa851a9c6d9390e3c5051a775ec8a85b`
- [reproduction.zip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-sasrec-s2/reproduction.zip) — SHA-256 `cd03389f69acb9b99aa5666a35d48525c283553e5261d80328e98cf2b1c16047`
- [SHA256SUMS](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-sasrec-s2/SHA256SUMS) — SHA-256 `997069da6914de18bb0e7248c4dfba5a0efca344ff9af589ade8268e8b3726c1`
- [topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-sasrec-s2/topk.csv.gz) — SHA-256 `564d5881b55d98b7f254244c2105d74ce3f44dd9fa30959d0456b2a0482f51f6`
- [train_edited.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-sasrec-s2/train_edited.csv.gz) — SHA-256 `9cd59f4b210f92c6268d113fbdfa47deb117011dc1099891a9f6110cd9eb02b6`

All 26 executed source/YAML files match the uploaded archive byte for byte. Compared with the inspected current yeji snapshot, differences or missing files: `src/interventions/hsd.py`. The executed archive, not a substituted current branch, is included in reproduction.zip.

Checkpoint verification regenerated Top-50 from the existing best SASRec checkpoint with training skipped. All **302,000 user/rank/item recommendations** match the original export exactly. See [checkpoint-verification.json](checkpoint-verification.json).
