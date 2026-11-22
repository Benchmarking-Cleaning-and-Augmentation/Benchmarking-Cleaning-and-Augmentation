# Session F seed 3 · Baby Products coserec(insert-only) × BPR

담당 run `coserec-5pct-BPR-s3` 1개의 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가가 모두 성공했습니다(`state: completed`, exit 0). 실패·재시작 없이 한 번에 끝났고(약 37.5분), 같은 머신에서 큐를 중복 실행하지 않았습니다. LightGCN, SASRec, 다른 seed·기법은 실행하지 않았습니다. 가중치와 top-50 CSV는 올리지 않았습니다.

## 테스트 지표 @20 (seed 1·2는 다른 세션이 올린 결과)

| seed | 최적 epoch | valid NDCG@20 | Recall | NDCG | ARP | Gini | Coverage |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 (`../session_F/`) | 14 | 0.0153 | 0.03266 | 0.01303 | 1248.8 | 0.9940 | 0.2920 |
| 2 (`../session_F_extra_seeds/`) | 14 | 0.0158 | 0.03234 | 0.01313 | 1282.9 | 0.9941 | 0.2901 |
| **3 (이 run)** | 14 | 0.0154 | 0.03220 | 0.01262 | 1281.6 | 0.9939 | 0.2922 |

seed 3의 K=10/50 전체 지표(반올림 없음)는 [metrics.csv](metrics.csv)에 있습니다(Recall@10 0.01930, NDCG@10 0.00939, Recall@50 0.06063, NDCG@50 0.01820). `n_users_ranked`와 `n_users_with_truth`는 둘 다 150,777입니다. 학습은 epoch 39에서 5회 연속 비개선으로 종료했고 최적은 epoch 14입니다(검증 epoch 4 0.0144, 9 0.0153, **14 0.0154**, 19 0.0153, 24 0.0149, 29 0.0148, 34 0.0144, 39 0.0143).

## 조건과 해석상 주의

1. **seed 3은 편집과 학습을 함께 바꿨습니다.** `apply_methods.py --seed 3 --methods coserec`로 coserec이 뽑는 삽입 샘플을 seed 3으로 새로 만들었고, `run_experiments.py --shard F --seed 3 --backbones BPR`로 모델 초기화·negative sampling도 seed 3으로 학습했습니다. 그래서 변동의 원인을 하나로 가를 수 없습니다.
2. **단일 seed 결과라 유의성을 주장하지 않습니다.** 세 seed 사이 NDCG@20 차이(0.0126~0.0131)는 작지만, 이 표만으로 기법 효과를 확정하지 않습니다.
3. **편집 train SHA-256: `1cf9b544def5f2d907d9e7e58f4102d83ebcdb322005383ab80a75bc606e541f`** (`runs/baby_products/interventions/coserec-s3/train_edited.csv`, 학습 run 폴더의 사본과 같음). LightGCN seed 3을 맡은 다른 세션의 편집과 같아야 하니 대조해 주세요.
4. 재시작으로 다시 돈 run은 없습니다. 이 run은 단일 시도로 완료됐습니다.

편집 내용: 방향 `add`, 추가 46,976건, 삭제 0건, train 939,529 → 986,505건, insert-only(`sub_frac` 0, 코사인 공기 유사도, 이웃 20개, `history_length` 사용자 가중, 인접 삽입). 근거는 [manifests/coserec-s3.edit-manifest.json](manifests/coserec-s3.edit-manifest.json)과 [provenance](manifests/coserec-s3.provenance.json)입니다.

## 환경

- 실행 커밋: `youngmin@49df29b08febf6bac8334498400b60b9e38d3034`
- 데이터: 사용자 150,777 / 상품 36,013 / train 939,529 / valid·test 각 150,777(가이드와 일치)
- 하드웨어: Intel Xeon 2.10GHz 4코어, RAM 15GB, GPU 없음(`--device cpu`)
- 소프트웨어: Python 3.12, torch 2.15.0(CUDA 빌드, CPU로 실행), RecBole 1.2.1. 학습 코드는 `method/coserec@9cf11dd` 고정본이고 BPR은 시퀀스 코드를 쓰지 않습니다. 이 run에는 jemalloc을 쓰지 않았습니다(BPR은 텐서가 작아 영향이 거의 없음).

## 가중치 보관 상태: `not_uploaded`

체크포인트 `BPR-Nov-21-2026_08-37-51.pth`(143,465,659 bytes)와 top-50 CSV의 크기·SHA-256은 [weights.json](weights.json)에 있습니다. 경로는 이 컨테이너 안의 것이고 외부에 올리지 않았습니다. 컨테이너가 재부팅·회수되면 사라질 수 있습니다.
