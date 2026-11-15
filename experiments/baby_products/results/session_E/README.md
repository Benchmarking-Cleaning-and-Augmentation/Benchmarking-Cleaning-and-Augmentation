# Session E · Baby Products uniform_prune 최종 결과

담당 uniform_prune BPR·LightGCN 두 run 모두 학습, 최적 체크포인트 복원, 사용자 150,777명의 top-50 추천 생성, K=10/20/50 평가에 성공했습니다(두 run 모두 exit 0). 실패 로그는 없습니다. uniform_prune SASRec은 작업 G로 넘겨 이 세션에서 학습하지 않았습니다.

## 테스트 지표 @20

| 백본 | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 0.031318 | 0.012278 | 1346.208528 | 0.014021 | 0.994968 | 0.276956 | 0.000712 |
| LightGCN | 0.033128 | 0.013668 | 713.569719 | 0.015683 | 0.976705 | 0.410407 | 0.001469 |

K=10/20/50 전체 지표(반올림 없음)는 [metrics.csv](metrics.csv)에 있습니다. 위 표는 테스트 성능이고, 아래 표의 검증 성능과는 다른 값입니다. 두 run 모두 `n_users_ranked`와 `n_users_with_truth`가 150,777이라 작업 G의 SASRec과 같은 사용자 집합으로 비교할 수 있습니다.

| 백본 | 학습한 epoch 수 | 최적 epoch (0부터 시작) | 최적 valid NDCG@20 | 전체 소요 |
|---|---:|---:|---:|---|
| BPR | 40 | 14 | 0.0152 | 약 32분 |
| LightGCN | 80 | 54 | 0.0189 | 약 7시간 47분 |

- 소요 시간에는 데이터 로딩, 학습, 검증, 추천 생성, 평가가 모두 들어 있습니다.
- LightGCN의 epoch 54 검증값은 epoch 49와 같은 0.0189였고, RecBole은 동점도 개선으로 보므로 epoch 54가 최적으로 선택됐습니다.

## 데이터·학습 조건과 출처

- **데이터:** Amazon Reviews 2023 `Baby_Products`, 공식 5-core leave-last-out 분할입니다.
  - 사용자 150,777명, 상품 36,013개, train 939,529건 / valid 150,777건 / test 150,777건
  - [data-sha256.json](data-sha256.json)의 다섯 파일 해시는 세션 D와 모두 같습니다(`meta.json` 포함).
- **uniform_prune 편집:**
  - 예산(train의 5%) 46,976건을 모두 제거해 train이 892,553건이 됐습니다.
  - 편집 소스는 `yeji` 커밋 `9a6af506`입니다. 편집된 train 해시는 [edited-train-sha256.json](edited-train-sha256.json)에 있고 세션 G와 같습니다.
  - 이 편집으로 test 사용자 4명의 train 상호작용이 0건이 됐습니다. BPR·LightGCN은 test.csv의 사용자 전체를 추천 대상으로 삼으므로 이 4명도 학습되지 않은 임베딩으로 추천을 받았고, 프루닝 효과로 보고 그대로 두었습니다.
- **학습 설정:**
  - seed 1, 최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 기준 모델 선택, 전체 상품 대상 평가
  - 인기도와 head/tail 구분은 편집 전 train 기준으로 고정했고, 나머지 하이퍼파라미터는 동결된 config를 그대로 썼습니다.
- **환경:**
  - CPU 4코어(Intel Xeon, 클라우드 컨테이너), 메모리 15GiB, GPU 없음(`--device cpu`)
  - Python 3.12.3, PyTorch 2.15.0(PyPI 빌드, CUDA 미사용), RecBole 1.2.1
  - `download.pytorch.org`가 차단돼 CPU 전용 휠 대신 PyPI torch를 설치했습니다.
- **학습 코드:** `method/coserec` 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 동결된 코드로 학습했습니다. 코드와 설정은 바꾸지 않았습니다.
- **실행 기록:**
  - 큐는 `youngmin` `19d6455`에서 `--shard E --device cpu`로 시작했습니다.
  - LightGCN 학습 중에 SASRec을 작업 G로 넘기기로 해, `66c338c`에서 shard E를 BPR·LightGCN 2회로 다시 정의했습니다.
  - 실행 중인 큐는 이전 정의(SASRec 포함)를 메모리에 올린 상태였으므로, LightGCN 학습 프로세스는 그대로 두고 큐 프로세스만 멈췄습니다. SASRec은 한 번도 시작되지 않았습니다.
  - LightGCN 학습이 끝난 뒤 [finish_lightgcn.py](finish_lightgcn.py)가 큐와 같은 `evaluate.py` 명령으로 평가하고 상태를 기록했습니다. 경위는 [logs/queue-E.log](logs/queue-E.log)와 [training-status.json](training-status.json)의 `note`에 있습니다.
- **함께 보관한 파일:** [manifests/](manifests/), [logs/](logs/), [training-status.json](training-status.json), [data-meta.json](data-meta.json)

## 가중치 보관

가중치는 이 커밋에 넣지 않았습니다. [WEIGHTS_HANDOFF.md](../../WEIGHTS_HANDOFF.md)의 기법-모델 규칙에 따라 패키지 두 개를 만들어 두었습니다. 패키지 정보는 [archive.json](archive.json)에, 원본 체크포인트 정보는 [weights.json](weights.json)에 있습니다.

| 패키지 | 크기 | SHA-256 |
|---|---:|---|
| `uniform-prune-bpr.tar.gz` | 176,599,132 B | `5639ab51538e3b8c53681e7076b347524bde6e65e6c7909a3b199dcb8276b9b5` |
| `uniform-prune-lightgcn.tar.gz` | 219,185,544 B | `8b47d85a4279277ef8e2abbffe86da36008b27fe09967a0c575fbcff75fc63d1` |

패키지 안에 들어 있는 것:
- 가중치 `weights/uniform-prune-<bpr|lightgcn>.pth` (원본 체크포인트와 SHA-256 동일)
- train, valid, test, item_stats, meta, train_edited
- 실제로 실행한 소스와 config, `pip freeze` 결과
- 지표, run manifest, 편집 provenance, 로그
- 파일별 SHA-256을 담은 `MANIFEST.json`

top-50 원본 CSV(run마다 약 308MiB)는 패키지에서 뺐습니다.

**가중치 패키지와 top-50 CSV는 이 클라우드 컨테이너 안에만 있고, 외부로 업로드하지 않았습니다.** 컨테이너는 비활성 상태가 길어지면 회수되며, 그때 이 파일들도 사라집니다. 보관하려면 그 전에 옮겨야 합니다.
