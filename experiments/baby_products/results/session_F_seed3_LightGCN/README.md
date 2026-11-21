# Session F 추가 seed · Baby Products coserec(증강만) × LightGCN (seed 3)

잠긴 18회 감사(seed 1) 밖의 **추가 seed 단일 run**입니다. BPR seed 3은 다른 세션이 돌렸고, seed 1·2와 다른 기법은 이 폴더에 없습니다.

## 성공 여부 (각각 따로)

| 단계 | 결과 |
|---|---|
| 학습 | 성공. 75 epoch, 최적 epoch 49(0부터 셈), valid NDCG@20 0.0192. 최적 이후 검증 5번(epoch 54–74) 연속 개선이 없어 조기 종료 |
| 추천(score) 생성 | 성공. 150,777명 × top-50 (`topk.csv`, Git에 올리지 않음) |
| 평가 | 성공. K=10/20/50, `n_users_ranked`·`n_users_with_truth` 모두 150,777 |

로그에 `COMPLETED coserec-5pct-LightGCN-s3`가 있고 종료 코드는 0입니다. 재시작으로 다시 돈 적은 없습니다(**재시작 0회**, 한 번에 끝까지 실행). 실행은 2026-11-21 08:36:56Z~14:54Z, 약 6시간 18분입니다.

## 테스트 지표 @20

| 백본 | seed | 최적 epoch | valid NDCG@20 | Recall | NDCG | ARP | Gini | Coverage | Tail recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGCN | 3 | 49 | 0.0192 | 0.034302 | 0.014444 | 761.8187 | 0.978573 | 0.410602 | 0.001247 |

반올림하지 않은 K=10/20/50 전체 지표는 [metrics.csv](metrics.csv)에 있습니다. 검증 NDCG@20은 epoch 4~74에서 0.0149 / 0.0152 / 0.0154 / 0.0157 / 0.0165 / 0.0174 / 0.0183 / 0.0188 / 0.0191 / **0.0192** / 0.0190 / 0.0188 / 0.0186 / 0.0181 / 0.0178입니다.

- seed 3은 coserec 편집 샘플링과 모델 학습(초기화·negative sampling)을 **함께** 바꿉니다. 그래서 seed 1과의 차이를 하나의 원인으로 가를 수 없습니다.
- **단일 seed라 유의성을 주장하지 않습니다.** 점추정만 보고합니다.

## 편집 조건

- 증강만(insert): `operator=insert`, `sub_frac=0.0`, `direction=add`, 추가 46,976건(예산과 같음), 삭제 0건, train 939,529 → 986,505건. 학습 전에 manifest로 확인했습니다([manifests/](manifests/)).
- **편집 train SHA-256:** `1cf9b544def5f2d907d9e7e58f4102d83ebcdb322005383ab80a75bc606e541f` ([edited-train-sha256.json](edited-train-sha256.json)). 같은 편집 seed로 BPR을 맡은 세션의 `coserec-s3/train_edited.csv`와 같은 값이어야 합니다. 그 세션의 값은 이 세션에서 확인하지 못했습니다.
- 설정·데이터·예산은 가이드 그대로입니다(최대 300 epoch, eval_step 5, stopping_step 4, valid NDCG@20 기준, embedding 64, lr 0.001). 줄인 것이 없습니다.

## 환경

- 실행: `python experiments/baby_products/run_experiments.py --shard F --seed 3 --backbones LightGCN --device cpu`
- 러너 커밋 `49df29b`(`youngmin`, 학습 코드는 `method/coserec` 커밋 `9cf11dda…`). CPU 4코어(Intel Xeon 2.10GHz), 메모리 15GiB, GPU 없음. PyTorch 2.15.0+cpu, RecBole 1.2.1, Python 3.12. jemalloc(`LD_PRELOAD`)은 속도에만 영향을 줍니다.
- 가중치와 top-50 CSV는 올리지 않았고 파일명·크기·SHA-256은 [weights.json](weights.json)에 `not_uploaded`로 적었습니다.
- 파일: [logs/](logs/) · [manifests/](manifests/) · [training-status.json](training-status.json)(이 run만 발췌)
