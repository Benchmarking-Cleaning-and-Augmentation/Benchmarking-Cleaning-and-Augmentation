# Session D · Baby Products repeat_add 최종 결과

담당 repeat_add BPR·LightGCN 두 run 모두 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가에 성공했습니다(두 run 모두 exit 0). 실패 로그는 없습니다. repeat_add SASRec은 작업 H로 넘겨 이 세션에서 학습하지 않았습니다.

## 테스트 지표 @20

| 백본 | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 0.033069 | 0.012900 | 1280.841455 | 0.014827 | 0.994474 | 0.279455 | 0.000801 |
| LightGCN | 0.034302 | 0.014591 | 703.754014 | 0.015953 | 0.974929 | 0.423958 | 0.001469 |

K=10/20/50 전체 지표(반올림 없음)는 [metrics.csv](metrics.csv)에 있습니다. 위 표는 테스트 성능이고, 아래 표의 검증 성능과는 다른 값입니다.

| 백본 | 학습한 epoch 수 | 최적 epoch (0부터 시작) | 최적 valid NDCG@20 | 전체 소요 |
|---|---:|---:|---:|---|
| BPR | 40 | 14 | 0.0151 | 약 40분 |
| LightGCN | 80 | 54 | 0.0192 | 약 8시간 47분 |

- BPR 평가 완료: 2026-11-14 17:59경(한국 시간)
- LightGCN 평가 완료: 2026-11-15 02:46경(한국 시간)
- 소요 시간에는 데이터 로딩, 학습, 검증, 추천 생성, 평가가 모두 들어 있습니다.
- LightGCN의 epoch 54 검증값은 epoch 49와 같은 0.0192였습니다. RecBole은 동점(`>=`)도 개선으로 보기 때문에 epoch 54가 최적으로 선택됐습니다. 조기 종료는 개선이 없는 검증이 `stopping_step+1` = 5번 연속 나온 뒤에 걸렸습니다.

## 데이터·학습 조건과 출처

- **데이터:** Amazon Reviews 2023 `Baby_Products`, 공식 5-core leave-last-out 분할입니다.
  - 사용자 150,777명, 상품 36,013개
  - train 939,529건 / valid 150,777건 / test 150,777건
  - [data-sha256.json](data-sha256.json)의 train, valid, test, item_stats 해시는 세션 A와 같습니다. `meta.json`은 원본 파일의 절대 경로만 달라 해시가 다르고, 나머지 내용은 같습니다.
- **repeat_add 편집:**
  - 예산(train의 5%) 46,976건을 모두 사용해 train이 986,505건이 됐습니다.
  - 편집은 전부 기존 (사용자, 상품) 쌍을 복제한 것입니다. 새 쌍이 추가된 것이 아니라 기존 상호작용의 가중치가 커진 셈입니다.
  - 편집 소스는 `yunji` 커밋 `2749d9c4`입니다. 편집된 train의 해시는 [edited-train-sha256.json](edited-train-sha256.json)에 있습니다.
- **학습 설정:**
  - seed 1, 최대 300 epochs, eval_step=5, stopping_step=4
  - valid NDCG@20이 가장 높은 모델을 고르고, 평가는 전체 상품을 대상으로 했습니다.
  - 인기도와 head/tail 구분은 편집 전 train 기준으로 고정했습니다.
  - 나머지 하이퍼파라미터는 동결된 config를 그대로 썼습니다.
- **환경:**
  - CPU 4코어(Intel Xeon, 클라우드 컨테이너), 메모리 15GiB, GPU 없음(`--device cpu`)
  - Python 3.12.3, PyTorch 2.15.0(PyPI 빌드, CUDA 미사용), RecBole 1.2.1
  - `download.pytorch.org`가 차단돼 CPU 전용 휠 대신 PyPI torch를 설치했습니다.
- **학습 코드:** `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 동결된 코드로 학습했습니다.
- **실행 기록:**
  - 큐는 `youngmin` `19d6455`에서 `--shard D --device cpu`로 시작했습니다.
  - shard D는 실행 도중 `7d2c594`에서 BPR·LightGCN 2회로 다시 정의됐습니다.
  - 이미 실행 중이던 큐는 이전 정의(SASRec 포함)를 메모리에 올린 상태였습니다. 그래서 LightGCN 완료 직후 감시 스크립트가 큐를 멈췄습니다.
  - 그 사이 SASRec이 1초 미만 시작됐지만 학습은 하지 않았고(로그 0줄), 빈 run 폴더와 상태 항목은 지웠습니다.
  - [training-status.json](training-status.json)에 이 경위가 `note`로 남아 있습니다.
- **함께 보관한 파일:** [manifests/](manifests/), [logs/](logs/), [training-status.json](training-status.json), [data-meta.json](data-meta.json)

## 가중치 보관

가중치 두 파일은 합계 약 319MiB입니다. 파일마다 GitHub 일반 파일 제한(100MiB)을 넘어서 이 커밋에는 넣지 않았습니다. [weights.json](weights.json)에 파일명, 크기, SHA-256, 현재 머신의 로컬 경로를 적어 두었습니다. top-50 원본 CSV(run마다 약 308MiB)도 run 디렉터리에만 있습니다.

**가중치와 top-50 CSV는 이 클라우드 컨테이너 안에만 있고, 외부로 업로드하지 않았습니다.** 컨테이너는 비활성 상태가 길어지면 회수되며, 그때 이 파일들도 사라집니다. 보관하려면 그 전에 옮겨야 합니다.
