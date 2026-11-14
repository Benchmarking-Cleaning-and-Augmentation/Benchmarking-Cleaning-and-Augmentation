# Session F · Baby Products coserec(증강 전용) 최종 결과

이 세션은 coserec BPR과 LightGCN 두 run을 맡았습니다. 두 run 모두 아래 단계를 끝까지 성공했고, 종료 코드는 둘 다 0입니다. 실패 로그는 없습니다.

- 학습
- 최적 체크포인트 복원
- 사용자 150,777명의 top-50 추천 생성
- K=10/20/50 평가

coserec SASRec은 작업 J로 넘겼기 때문에 이 세션에서는 학습하지 않았습니다.

**CoSeRec은 증강(insert)만 적용했습니다(`--sub_frac 0`).** 이전에 쓰던 원본 기본값 sub_frac=0.5는 insert와 substitute를 섞는 설정이었고, 그 결과는 폐기했습니다. 경위는 아래 "실행 기록"에 있습니다.

## 테스트 지표 @20

| 백본 | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 0.032664 | 0.013032 | 1248.765025 | 0.016018 | 0.993985 | 0.291950 | 0.000534 |
| LightGCN | 0.034707 | 0.014870 | 785.899802 | 0.013392 | 0.982473 | 0.363119 | 0.001358 |

반올림하지 않은 K=10/20/50 전체 지표는 [metrics.csv](metrics.csv)에 있습니다. 위 표는 테스트 성능이고, 아래 표는 검증 성능이라 값이 다릅니다.

| 백본 | 학습한 epoch 수 | 최적 epoch (0부터 셈) | 최적 valid NDCG@20 | 전체 소요 시간 |
|---|---:|---:|---:|---|
| BPR | 40 | 14 | 0.0153 | 약 42분 |
| LightGCN | 70 | 44 | 0.0195 | 약 9시간 2분 |

- BPR 평가 완료 시각: 2026-11-14 21:26경(한국 시간)
- LightGCN 평가 완료 시각: 2026-11-15 06:28경(한국 시간)
- 소요 시간에는 데이터 로딩, 학습, 검증, 추천 생성, 평가가 모두 포함됩니다.
- LightGCN은 epoch 44 이후 검증 5번(epoch 49–69) 동안 개선이 없어서 조기 종료됐습니다.

## 데이터·학습 조건과 출처

- **데이터:** Amazon Reviews 2023 `Baby_Products`의 공식 5-core leave-last-out 분할을 썼습니다.
  - 사용자 150,777명, 상품 36,013개
  - train 939,529건, valid 150,777건, test 150,777건
  - [data-sha256.json](data-sha256.json)에서 train, valid, test, item_stats의 해시는 세션 A와 같습니다. `meta.json`은 원본 파일의 절대 경로만 달라서 해시가 다릅니다.
- **coserec 편집(증강 전용):**
  - 예산은 train의 5%인 46,976건이고 모두 썼습니다. 46,976건 전부 co-occurrence cosine 이웃(top 20) 상품을 사용자 시퀀스에 삽입한 것입니다.
  - 제거나 치환한 상호작용은 없습니다. 원본 train 939,529행이 그대로 남아 있고, 그 결과 train은 986,505건입니다.
  - 추가한 쌍은 46,976개입니다. 그중 기존 train 쌍과 중복되거나 valid/test와 겹치는 쌍은 0개입니다.
  - 사용자 가중치는 history_length, 타임스탬프는 adjacent입니다.
  - manifest에는 `"operator": "insert"`, `"direction": "add"`, `"sub_frac": 0.0`으로 기록됩니다.
  - 편집 소스는 `method/coserec` 커밋 `9cf11dda`의 `src/interventions/coserec.py`이고, `--sub_frac 0`으로 실행했습니다.
  - 편집된 train의 해시는 [edited-train-sha256.json](edited-train-sha256.json)에 있습니다.
- **학습 설정:**
  - seed 1, 최대 300 epochs, eval_step=5, stopping_step=4
  - valid NDCG@20이 가장 높은 모델을 선택했고, 평가는 전체 상품을 대상으로 했습니다.
  - 인기도와 head/tail 구분은 편집 전 train 기준으로 고정했습니다.
  - 나머지 하이퍼파라미터는 동결된 config 그대로입니다.
- **환경:**
  - CPU 4코어(Intel Xeon 2.10GHz, 클라우드 컨테이너), 메모리 15GiB, GPU 없음(`--device cpu`)
  - Python 3.12, PyTorch 2.15.0(PyPI 빌드, CUDA는 쓰지 않음), RecBole 1.2.1
  - `download.pytorch.org`가 차단돼서 CPU 전용 휠 대신 PyPI의 torch를 설치했습니다.
- **학습 코드:** `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 동결된 코드를 썼습니다.
- **함께 보관한 파일:** [manifests/](manifests/), [logs/](logs/), [training-status.json](training-status.json), [data-meta.json](data-meta.json)

## 실행 기록

1. 처음 큐는 `youngmin` `19d6455`에서 `--shard F`로 시작했습니다. 당시 F는 3회(BPR, LightGCN, SASRec)였고, coserec 편집은 원본 기본값 sub_frac=0.5로 만들었습니다. 이 편집은 insert 23,488건과 substitute 11,744쌍으로 이뤄졌고, train은 963,017건이었습니다.
2. 이 설정으로 BPR을 끝까지 돌렸습니다(test NDCG@20 0.0130). LightGCN이 학습 중일 때 SASRec을 작업 J로 분리했고, 큐가 SASRec을 시작하기 전에 큐만 멈췄습니다.
3. 이후 CoSeRec을 증강 전용으로 바꾸기로 했습니다(`youngmin` `85baf7d`).
   - epoch 19까지 진행했던 sub_frac=0.5 LightGCN은 중단했습니다.
   - sub_frac=0.5의 편집 파일, BPR 결과, LightGCN 진행분은 무효로 처리했습니다. 집계에서 빼고, 이 머신의 `runs/baby_products/archive/coserec-sub_frac0.5/`에만 남겨 두었습니다.
4. 증강 전용 편집을 다시 만든 다음 `--shard F`(BPR, LightGCN 2회)로 처음부터 다시 학습했습니다. 이 폴더의 결과는 모두 이 재실행에서 나온 것입니다.

## 가중치 보관

가중치 두 파일은 합쳐서 약 319MiB입니다. 파일 하나하나가 GitHub 일반 파일 제한(100MiB)을 넘어서 이 커밋에 넣지 않았습니다. 파일명, 크기, SHA-256, 현재 머신의 로컬 경로는 [weights.json](weights.json)에 적어 두었습니다. top-50 원본 CSV(run마다 약 308MiB)도 run 디렉터리에만 있습니다.

**가중치와 top-50 CSV는 이 클라우드 컨테이너 안에만 있고 외부로 올리지 않았습니다.** 컨테이너는 오래 비활성 상태가 되면 회수되고, 그때 이 파일들도 함께 사라집니다. 보관하려면 그 전에 다른 곳으로 옮겨야 합니다.
