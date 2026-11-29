# ML-1M × HSD × SASRec — backbone seed 1

Status: training, Top-50 generation and final evaluation succeeded. GitHub Release upload and download SHA-256 verification succeeded. Existing A–L and HSD/BPR result formats were inspected; see [format reference](../format-reference.json).

## Test @20

| Metric | Value |
|---|---:|
| recall@20 | 0.2698344572468672 |
| ndcg@20 | 0.2338778918571877 |
| arp@20 | 621.3598261589405 |
| aplt@20 | 0.38629966887417216 |
| tail_recall@20 | 0.17027831834684565 |
| tail_recall_support@20 | 5079.0 |
| gini@20 | 0.6576791094111079 |
| coverage@20 | 0.800351288056206 |

All K=10/20/50 metrics retain their original decimal strings in [metrics.csv](metrics.csv).

## Data and seeds

HSD cleaning seed **1**; backbone training seed **1**; original preprocessing seed **0**. The attached `hsd_prepared` output was copied using `src/interventions/hsd.py --reuse_from`, with `--seed 1 --budget_frac 0.05`. No HSD model was trained here. Cleaning model: GRU4Rec, upstream commit `9c146a0829bdde98fcca7b3076fef40a00690580`; its weights were not supplied and are unavailable. The provided `.pth` is the trained SASRec recommendation backbone, not the HSD cleaning model.

Train: **799721 → 759735**, **39986** full rows removed; actual fraction **0.049999937478195519**, actual percent **4.999993747819552%**. Seeds 1/2/3 share the same edited train SHA-256: `9c722bbae08521ebf9644a76aea599a52f00b012d74b477875fff0e930db7bd8`. Original split hashes are in [data-sha256.json](data-sha256.json).

## Training and evaluation

Best epoch **86 (zero based)**; validation NDCG@20 **0.1312**. CPU, original `config/sasrec.yaml`, max 300 epochs, stopping_step 10, learning rate 0.001, train/eval batch 2048/4096, CE loss with no negative sampling, hidden size 64, 2 layers, 2 heads, dropout 0.5, history length 50, recommendation Top-50. Final evaluator: `src/evaluate.py --ks 10 20 50` on original test.csv and original item_stats.csv. [Resolved checkpoint config](resolved-config.json) and [execution commands/timing](execution-record.json) preserve actual settings.

Seed 1 resumed from epoch 44 without the original RNG state, as explicitly approved; later recovery restored RNG. This is not an uninterrupted seed-1 trajectory.

Logged training **149474.48 s**, validation **2761.13 s**, sum **152235.61000000002 s**; HSD reuse **5.122500254000002 s**; final evaluation **1.4807054980046814 s**. Logged sums include repeated completed phases and exclude interrupted partial phases. Separate recommendation-generation duration is **unverified/not recorded**; do not infer it or add overlapping process wall times.

## Code provenance

Uploaded archive `Benchmarking-Cleaning-and-Augmentation-yeji-hsd (1).zip`; original source and YAML hashes match the preserved baseline. Benchmark Git commit is **unverified** (uploaded archive has no verified Git provenance; the uploaded source has no verified Git revision). Release reproduction.zip contains the source, actual configuration, frozen dependencies and recovery wrappers. Original `run_backbone.py` remained unchanged; wrappers added recovery/checkpoint instrumentation.

## Release files

Planned tag: `hsd-ml1m-sasrec-s1`. Release: https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-ml1m-sasrec-s1. [weights.json](weights.json) identifies the best SASRec checkpoint. Assets: `best-sasrec.pth`, `topk.csv.gz`, `train_edited.csv.gz`, `reproduction.zip`, `SHA256SUMS`. All five Release assets were downloaded again and matched the local SHA-256 and byte size. No pre-existing assets were overwritten.

Source archive SHA-256: `e06f984562f09216cbd8b8d02eb6e7b1b2d8d1309290559244bf7267ba0676df`. File hashes: [code-provenance.json](code-provenance.json). Original and verification logs: [logs/](logs/).

CPU thread configuration: OMP/MKL/OPENBLAS=4, recorded in run_training.py and continue_experiment.py.

### Verified downloads

- [best-sasrec.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-sasrec-s1/best-sasrec.pth) — SHA-256 `8c23d64d20b764aba9af73f6a6586dc9ae97889b19567a30e54dab404521fdc0`
- [reproduction.zip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-sasrec-s1/reproduction.zip) — SHA-256 `4bd8ef6e442cffc8553f57d595d5ad839f3685a4e8b0a6c5b92c8396d6c5cdaa`
- [SHA256SUMS](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-sasrec-s1/SHA256SUMS) — SHA-256 `8c3e7ea97b91d8b2ca4593e1d3e7443dcbb2e46d2473bf76549ad48f53beef06`
- [topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-sasrec-s1/topk.csv.gz) — SHA-256 `b2ac04169e17344aa17a0d67f21106905b7c70082f58b0415d6b96976a8e1d37`
- [train_edited.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-ml1m-sasrec-s1/train_edited.csv.gz) — SHA-256 `9cd59f4b210f92c6268d113fbdfa47deb117011dc1099891a9f6110cd9eb02b6`

All 26 executed source/YAML files match the uploaded archive byte for byte. Compared with the inspected current yeji snapshot, differences or missing files: `src/interventions/hsd.py`. The executed archive, not a substituted current branch, is included in reproduction.zip.

Checkpoint verification regenerated Top-50 from the existing best SASRec checkpoint with training skipped. All **302,000 user/rank/item recommendations** match the original export exactly. See [checkpoint-verification.json](checkpoint-verification.json).
