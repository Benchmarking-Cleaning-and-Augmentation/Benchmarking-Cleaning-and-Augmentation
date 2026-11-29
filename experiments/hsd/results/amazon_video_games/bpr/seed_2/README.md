# Amazon Video Games — HSD × BPR / backbone seed 2

| Backbone | State | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | completed | 0.0678964141744581 | 0.0297285543289523 | 320.10962252801755 | 0.1065089381819716 | 0.0118738082856647 | 0.8901580977871082 | 0.8215289707949399 |

## 모델 선택과 실행 시간

- 최적 epoch: **96 (0 기준; 97번째 epoch)**, valid NDCG@20 **0.0434**. 총 108 epochs 학습 후 조기 종료.
- HSD 재사용: 3.812166초; 학습·검증·Top-50 내보내기: 2076.949824초; 최종 평가: 14.316185초.
- 실행 단계 합계: 2095.079419초. 대기 포함 wall time: 2095.079419초. Top-50 내보내기 시간은 별도 계측되지 않아 백본 실행 시간에 포함됩니다.
- 학습·추천 생성·최종 평가 exit code 모두 0. 사용자 94,762명, 추천 4,738,100행, K=10·20·50 최종 평가 성공.

## 정제 seed와 백본 seed

HSD 정제 seed는 **1**, BPR 학습 seed는 **2**입니다. 첨부 `hsd_prepared_video_games.zip`의 삭제 결과를 `src/interventions/hsd.py --reuse_from /workspace/input/prepared --seed 1 --budget_frac 0.05`로 별도 run 폴더에 재사용했습니다. `manifest.json`과 원본 `metrics.csv`의 `seed=1`은 HSD seed입니다. BPR seed는 `backbone_seed`를 사용합니다.

요청 삭제율 5%; 실제 **31,253 / 625,062 = 4.999984001587%**, train **625,062 → 593,809행**. seed 1·2·3은 다음 편집 train을 바이트 단위로 공유합니다.

`4b4af59271a24bf022478c2796f118d02bd3b2ff5a4b2f81e8d77cfc68fdb7c6`

원본 train/valid/test/item_stats 해시는 `data-sha256.json`, 편집 train 해시는 `edited-train-sha256.json`에 기록했습니다. 원본 valid/test 각 94,762행과 고정 인기도·tail 통계를 그대로 사용했습니다.

## 실제 학습·평가 설정과 코드 출처

CPU, OMP/MKL/OpenBLAS threads=4, BPR embedding_size=64, learning_rate=0.001, train_batch_size=2048, 최대 epochs=300, stopping_step=10, eval_step=1, valid NDCG@20, export_batch=512, Top-50, 최종 K=10/20/50. 사용자 승인으로 YAML의 eval_batch_size=4096만 CLI **6556928**로 덮어썼습니다. 모든 seed에 같은 값을 적용했습니다. 전체 실제 RecBole 설정은 `resolved-config.json`, 원래 YAML은 `bpr.yaml`에 있습니다.

코드는 첨부 `Benchmarking-Cleaning-and-Augmentation-yeji-hsd (1).zip`의 실행 당시 원본입니다. 실행된 src/*.py와 BPR YAML이 첨부 ZIP과 일치함을 확인했습니다. ZIP SHA-256: `e06f984562f09216cbd8b8d02eb6e7b1b2d8d1309290559244bf7267ba0676df`. ZIP에 Git 이력이 없어 **실행 소스의 Git commit은 미확인**이며, 현재 업로드 대상 `yeji` HEAD와 동일하다고 가정하지 않습니다. 파일별 해시는 `code-source.json`, 실제 소스·설정은 Release `reproduction-config.zip`에 보존합니다. HSD upstream revision은 첨부 정제 manifest의 `9c146a0829bdde98fcca7b3076fef40a00690580`입니다.

RecBole 1.2.1, Torch 2.15.0+cpu, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0. 최종 실행은 업로드 코드의 `_compat.py`만 사용했으며 RecBole collector는 원본으로 복원했습니다.

## 가중치와 검증

`weights.json`은 A–L 결과 폴더와 같은 backbone/checkpoint/bytes/sha256/local_path 키의 **JSON 배열**입니다. 여기에 있는 `.pth`는 HSD 편집 train으로 학습한 **추천 백본 BPR** 가중치입니다. **HSD 정제 모델 가중치는 첨부 파일과 이 채팅에 없어 미제공**이며, BPR 가중치와 혼동하지 않습니다.

결과 행·manifest·학습 로그·checkpoint의 seed/epoch/검증 점수를 대조했습니다. 최적 checkpoint로 사용자 32명의 Top-50을 재생성해 기존 파일의 아이템·순위와 정확히 일치함을 확인했습니다 (`checkpoint-verification.json`). 모든 Release 파일을 다시 다운로드해 원본 SHA-256과 대조했습니다. `metrics.csv`는 기존 최종 CSV의 지표 문자열 정밀도를 유지하고 두 seed 열만 명시하며, `original-metrics.csv`는 원래 파일을 그대로 보존합니다.

중단·재학습 없이 한 번의 BPR 학습과 최종 평가를 완료했습니다.

## GitHub Release 보관

[Seed 2 Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-amazon_video_games-bpr-s2)

- [BPR-Nov-17-2026_01-25-36.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-bpr-s2/BPR-Nov-17-2026_01-25-36.pth) — SHA-256 `a5cfd55ea70249ecb29239e995de8ed6e23005bfcb7e4fb8c61c7d50cf5d4a19`; 다운로드 재검증: passed.
- [reproduction-config.zip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-bpr-s2/reproduction-config.zip) — SHA-256 `084f93cc423803511cb2c1c11d133215c7137fd4a9d7c0428b67bd8b3a9c7c1b`; 다운로드 재검증: passed.
- [topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-bpr-s2/topk.csv.gz) — SHA-256 `6bbb725fc70fa96bbc5bfc0a6e9fe27028036ddc4572cfe123f1ab3e091a993f`; 다운로드 재검증: passed.
- [train_edited.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-bpr-s2/train_edited.csv.gz) — SHA-256 `0c07edade8956e28607c2aa01721d1efe45187c7f5722cc16a7c6fed3abe4613`; 다운로드 재검증: passed.
- [SHA256SUMS](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-bpr-s2/SHA256SUMS) — SHA-256 `de834b0f4b489a0ce8505df72d53ed30d88b19a482aea2ec919cdea5c3cc763f`; 다운로드 재검증: passed.
