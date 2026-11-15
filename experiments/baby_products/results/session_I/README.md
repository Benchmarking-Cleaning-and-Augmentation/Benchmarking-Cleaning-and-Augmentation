# Session I · Baby Products random_add × SASRec 최종 결과

이 세션은 random_add SASRec 한 run을 맡았습니다. 아래 단계를 끝까지 성공했고 종료 코드는 0입니다. 실패 로그는 없습니다.

- 학습 (epoch 49에서 조기 종료)
- 최적 체크포인트(epoch 24) 복원
- 사용자 150,777명의 top-50 추천 생성 (7,538,850행)
- K=10/20/50 평가

random_add BPR·LightGCN은 세션 C 담당이라 이 세션에서는 학습하지 않았습니다.

## 테스트 지표

| K | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.039223 | 0.021805 | 851.287679 | 0.068589 | 0.958137 | 0.623553 | 0.005431 |
| 20 | 0.058875 | 0.026746 | 780.801994 | 0.065644 | 0.954942 | 0.723628 | 0.007791 |
| 50 | 0.100606 | 0.034964 | 663.882932 | 0.065798 | 0.947763 | 0.835837 | 0.013334 |

반올림하지 않은 전체 지표는 [metrics.csv](metrics.csv)에 있습니다.

## 검증 경과 (valid NDCG@20)

| epoch (0부터 셈) | 4 | 9 | 14 | 19 | **24** | 29 | 34 | 39 | 44 | 49 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| valid NDCG@20 | 0.0237 | 0.0260 | 0.0258 | 0.0260 | **0.0262** | 0.0259 | 0.0259 | 0.0261 | 0.0260 | 0.0260 |

epoch 24 이후 검증 5번(epoch 29–49) 동안 개선이 없어 조기 종료됐습니다. 학습한 epoch 수는 50입니다. RecBole은 개선이 없는 검증 횟수가 stopping_step(4)을 넘을 때 멈추고, 동점(epoch 19의 0.0260)은 개선으로 셉니다.

## 데이터·학습 조건과 출처

- **데이터:** Amazon Reviews 2023 `Baby_Products` 공식 5-core leave-last-out 분할. 사용자 150,777명, 상품 36,013개, train 939,529건, valid/test 각 150,777건. [data-sha256.json](data-sha256.json)의 train, valid, test, item_stats, meta 해시는 세션 F와 같습니다.
- **random_add 편집:** 예산 46,976건(train의 5%)을 모두 사용해 train은 986,505건입니다. seed 1. 편집된 train 해시는 [edited-train-sha256.json](edited-train-sha256.json)에 있습니다.
- **학습 설정:** seed 1, 최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 기준 모델 선택, 전체 상품 대상 평가. SASRec config(`hidden_size` 64, 2 layers, 2 heads, `MAX_ITEM_LIST_LENGTH` 50, CE loss, lr 0.001, batch 2048)는 동결된 그대로입니다.
- **실행 커밋:** `youngmin` `15eee7f9d25586024714478a56f2981271afa1d7`. 학습 코드는 `method/coserec` `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 동결된 코드입니다.
- **환경:** CPU 4코어(Intel Xeon 2.10GHz, 클라우드 컨테이너), 메모리 15GiB, GPU 없음(`--device cpu`). Python 3.12, PyTorch 2.15.0(PyPI 빌드, CUDA 미사용), RecBole 1.2.1.
- **함께 보관한 파일:** [manifests/](manifests/), [logs/](logs/), [training-status.json](training-status.json), [data-meta.json](data-meta.json)

## 실행 기록 · jemalloc 재시작

1. 2026-11-14 11:43 UTC에 `--shard I`로 큐를 시작했습니다. glibc malloc 그대로였고 epoch 0이 1,824초 걸렸습니다. 이때 학습 프로세스는 10초당 page fault 약 186만 회, CPU 시간 29초 중 sys 10초였습니다.
2. 작업 K가 공유한 할당기 설정을 적용하려고 epoch 1 도중(12:32 UTC) 큐를 멈추고 처음부터 다시 시작했습니다. 학습 설정과 실행 명령은 바꾸지 않았습니다.
   - `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2`
   - `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`
3. 재시작 후 10초당 page fault 0회, sys 0초였고 epoch당 약 930~1,075초, 검증 약 27~31초였습니다. epoch 0 train loss(3878.7897)가 재시작 전과 같아 할당기 변경이 결과에 영향을 주지 않은 것으로 봅니다.
4. 재시작 후 학습·추천 생성·평가에 약 14.0시간 걸렸습니다(2026-11-15 02:32 UTC 완료).

학습 로그는 재시작 전후가 한 파일에 이어져 있고, 재시작 지점에 `=== restart ... with jemalloc ===` 표시가 있습니다. 재시작 전 큐 로그는 [logs/queue-I.before-jemalloc.log](logs/queue-I.before-jemalloc.log)입니다.

## 가중치 보관

가중치는 [weights.json](weights.json)에 원본 파일명, 크기, SHA-256을 적었습니다. [WEIGHTS_HANDOFF.md](../../WEIGHTS_HANDOFF.md) 규칙에 따라 `random-add-sasrec.tar.gz` 패키지(가중치 `weights/random-add-sasrec.pth`, 데이터·편집 train, 소스·config, 패키지 버전, 지표·로그 포함, top-50 CSV 제외)를 만들었습니다. 패키지 SHA-256은 `801bd4dbad67834e178e15e69e579f52804697d072a430f9f987608c86bf9db6`, 크기는 71,150,346바이트입니다. 가중치와 top-50 CSV는 Git에 커밋하지 않습니다.
