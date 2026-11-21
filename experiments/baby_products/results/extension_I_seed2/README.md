# Baby Products · random_add × SASRec 추가 seed 2 (세션 I 확장)

**이 결과는 잠긴 18회(seed 1)가 아닌 추가 seed 실험이며 seed 1 표와 섞지 않는다.** `run_experiments.py --shard I --seed 2`로 실행했고, 이 `--seed`는 **random_add 편집 추출과 SASRec 학습 seed를 함께** 2로 바꾼다(세션 C의 Baby 확장과 같은 규칙). KuaiRand-Pure 확장(편집 고정, 학습 seed만 변경)과 규칙이 다르므로 두 결과를 한 표에 합치지 않는다. 설정·데이터·예산(5%, 합성 46,976건)은 seed 1과 같다.

상태: **completed.** 학습 → 최적 체크포인트 복원 → 사용자 150,777명 top-50 생성 → K=10/20/50 평가가 모두 성공했고 종료 코드는 0이다(로그에 `COMPLETED random_add-5pct-SASRec-s2`).

- 최적 epoch **99**(0부터 셈), valid NDCG@20 **0.0264**. 이후 검증 5번(epoch 104–124)에서 개선이 없어 epoch 124에서 조기 종료했다. 학습한 epoch 수는 125다.
- 편집 train 986,505건(원본 939,529 + 합성 46,976), 중복 쌍 0. 편집 train SHA-256 `d7c6f97a…3729a57`(seed 1은 `5b79beeb…`로 다르며, 편집 seed가 다르므로 정상이다).
- 환경: CPU 4코어(Intel Xeon 2.10GHz), PyTorch 2.15.0(CUDA 미사용), RecBole 1.2.1, jemalloc(`LD_PRELOAD`, `MALLOC_CONF`, 속도만 영향). 저장소 커밋 `0f3f141b84`.

## 테스트 지표 (seed 1과 seed 2, 한 표의 순위가 아닌 변동 확인용)

| K | 지표 | seed 1 | seed 2 |
|---:|---|---:|---:|
| 10 | Recall | 0.039223 | 0.039064 |
| 10 | NDCG | 0.021805 | 0.021531 |
| 20 | Recall | 0.058875 | 0.058616 |
| 20 | NDCG | 0.026746 | 0.026434 |
| 50 | Recall | 0.100606 | 0.099080 |
| 50 | NDCG | 0.034964 | 0.034408 |
| 20 | ARP | 780.80 | 699.06 |
| 20 | Gini | 0.9549 | 0.9241 |
| 20 | Coverage | 0.7236 | 0.8606 |
| | 최적 epoch / valid NDCG@20 | 24 / 0.0262 | 99 / 0.0264 |

정확도(Recall·NDCG)는 두 seed가 비슷하지만 최적 epoch(24 vs 99)와 분포 지표(ARP, Gini, Coverage)는 크게 다르다. 이 seed는 편집과 학습을 함께 바꾸므로 차이가 편집 때문인지 학습 때문인지는 구분하지 못하고, seed 2개로 통계적 유의성을 주장하지 않는다. 전체 지표는 [random_add-5pct-SASRec-s2.metrics.csv](random_add-5pct-SASRec-s2.metrics.csv).

## 검증 경과 (valid NDCG@20, epoch는 0부터 셈)

| epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39 | 44 | 49 | 54 | 59 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 점수 | 0.0236 | 0.0261 | 0.0260 | 0.0260 | 0.0260 | 0.0262 | 0.0259 | 0.0259 | 0.0262 | 0.0261 | 0.0261 | 0.0261 | 0.0261 |

| epoch | 69 | 74 | 79 | 84 | 89 | 94 | **99** | 104 | 109 | 114 | 119 | 124 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 점수 | 0.0262 | 0.0261 | 0.0260 | 0.0261 | 0.0261 | 0.0263 | **0.0264** | 0.0262 | 0.0258 | 0.0259 | 0.0261 | 0.0261 |

점수는 소수점 넷째 자리로 기록되며 개선 여부는 반올림 전 값으로 판정된다(epoch 29·44·69·94·99가 갱신). 개선 없는 검증이 5번 쌓이면 멈춘다.

## 재시작 기록

첫 시도는 컨테이너가 재시작되어 epoch 19(검증 4번, 05:39 UTC)에서 끊겼다. Baby 학습은 이어하기를 지원하지 않아 **epoch 0부터 다시** 했고 같은 설정·코드·seed다. 로그 [random_add-5pct-SASRec-s2.log.txt](random_add-5pct-SASRec-s2.log.txt)에 두 시도가 이어서 들어 있으며 두 번째 시작은 `shims applied` 줄(72행 이후)부터다. 겹치는 구간에서 epoch별 train loss와 검증 점수(epoch 4, 9, 14, 19)가 첫 시도와 **같다**. 완료된 run은 두 번째 시도(2026-11-20 05:48 UTC ~ 11-21 15:15 UTC, 약 33.5시간)다.

## 가중치 보관

**`not_uploaded`.** 체크포인트(28.9MB)와 top-50 CSV(323MB)는 이 컨테이너의 런타임에만 있다. 컨테이너가 재시작·회수되면 사라진다. 크기와 SHA-256은 [weights.json](weights.json)에 있다.

## 파일

[status.json](status.json), [manifest](random_add-5pct-SASRec-s2.manifest.json), [편집 provenance](random_add-s2.provenance.json), [큐 로그](queue-I-s2.log), [편집 로그](intervene-random_add-s2.log).
