# Baby Products 재현 실험

Amazon Reviews 2023의 `Baby_Products`에 기존 Amazon Video Games 실험의 기법과 설정을 적용합니다. LLaRD와 LLMRec은 제외합니다.

## 데이터와 설정

공식 `5core/last_out_w_his` 분할을 사용합니다. train/valid/test 합집합은 원본 rating-only 데이터에 직접 반복 5-core를 적용한 결과와 평점·타임스탬프까지 일치함을 확인했습니다. 상품 식별자는 `parent_asin`입니다. 별도의 평점 제한은 적용하지 않습니다.

| 항목 | 개수 |
|---|---:|
| 원본 상호작용 | 5,953,891 |
| 5-core 상호작용 | 1,241,083 |
| 사용자 / 상품 | 150,777 / 36,013 |
| train / valid / test | 939,529 / 150,777 / 150,777 |

인기도는 편집 전 train에서 고정하고, head는 상품의 상위 20%입니다. 편집 예산은 train의 5%인 46,976건, seed는 1입니다.

| 기법 | 원본 브랜치 | 편집 후 train |
|---|---|---:|
| baseline | yunji | 939,529 |
| random_drop | yunji | 892,553 |
| random_add | yunji | 986,505 |
| repeat_add | yunji | 986,505 |
| uniform_prune | yeji | 892,553 |
| coserec | method/coserec | 986,505 |
| uniform_augmentation | 현재 브랜치 | 986,505 |

CoSeRec은 **증강(insert)만** 적용합니다(`--sub_frac 0`). 46,976건 전부 상관 아이템 삽입이며 제거·치환은 없습니다. cooccurrence cosine, 이웃 20개, history_length 사용자 가중치는 원본 기본값 그대로입니다. 이전에 쓰던 원본 기본값 sub_frac=0.5(insert 23,488 + substitute 11,744쌍, train 963,017)는 폐기했습니다. `uniform_augmentation`과 `random_add`는 seed 1에서 편집 파일의 SHA-256까지 동일합니다. 기본 학습 큐는 `random_add`만 포함하므로 **6개 조건 × 3개 백본 = 18회**입니다. 두 이름의 결과를 독립적인 실험 증거로 취급하지 않습니다.

공통 학습·평가 코드는 `method/coserec`의 고정 커밋을 사용합니다. 소스 커밋은 [sources.json](sources.json)에 기록합니다. YAML을 유지하고, Amazon 기록에 맞춰 최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 기준 모델 선택, top-50 추천, K=10/20/50 평가를 사용합니다.

## 실행

이 저장소의 README에 따라 PyTorch와 RecBole 런타임을 먼저 설치하고 Python 환경을 활성화합니다. 현재 준비된 클라우드에서는 `source /workspace/venvs/recsys/bin/activate`를 사용합니다. 데이터 다운로드에는 `mcauleylab.ucsd.edu`, 원본 소스 가져오기에는 GitHub 접근이 필요합니다. 저장소 루트에서 실행합니다.

```bash
python experiments/baby_products/prepare.py
python experiments/baby_products/apply_methods.py
python experiments/baby_products/run_experiments.py --dry-run
python experiments/baby_products/run_experiments.py --shard A --device cpu
```

`prepare.py`는 공식 분할 다운로드와 고정 소스 추출을 수행하며 worktree를 만들지 않습니다. `apply_methods.py`는 baseline과 다섯 편집 조건을 생성합니다. `uniform_augmentation` 별도 API를 확인하려면 다음을 실행합니다. 이 출력에 대한 중복 학습은 필요하지 않습니다.

```bash
python src/interventions/uniform_augmentation.py \
  --data data/amazon_baby_products \
  --out runs/baby_products/interventions/uniform_augmentation-s1 \
  --budget_frac 0.05 --seed 1
```

출력은 기본적으로 `runs/baby_products/` 아래에 저장됩니다. `BABY_EXPERIMENT_DIR`로 위치를 바꿀 수 있습니다. 원본 데이터, 편집 데이터, 체크포인트와 학습 결과는 Git에 포함하지 않습니다. 메서드별 출처는 `provenance.json`, 학습 진행 상태는 `training-status.json`, 상세 로그는 `logs/`, 완료된 지표는 `results/`에 기록됩니다.

## 12개 작업(A–L)에 배분

브랜치는 `youngmin`입니다. 새 세션에 복사할 B–L 작업 지시문과 설치·실행·결과 전달 절차는 [NEW_SESSION.md](NEW_SESSION.md)를 따릅니다. **기본값은 A 묶음(BPR·LightGCN 2회)**이며 전체 18회는 명시적인 `--shard all`로만 선택합니다.

| 묶음 | 담당 기법 | BPR | LightGCN | SASRec | 합계 |
|---|---|---:|---:|---:|---:|
| A · 현재 세션 | baseline | 1 | 1 | 0 | 2 |
| L · 별도 세션 | baseline | 0 | 0 | 1 | 1 |
| B · 진행 중 | random_drop | 1 | 1 | 0 | 2 |
| C · 진행 중 | random_add | 1 | 1 | 0 | 2 |
| D · 완료 | repeat_add | 1 | 1 | 0 | 2 |
| E · 진행 중 | uniform_prune | 1 | 1 | 0 | 2 |
| F · 완료 | coserec | 1 | 1 | 0 | 2 |
| G · 새 세션 | uniform_prune | 0 | 0 | 1 | 1 |
| H · 완료 | repeat_add | 0 | 0 | 1 | 1 |
| I · 새 세션 | random_add | 0 | 0 | 1 | 1 |
| J · 새 세션 | coserec | 0 | 0 | 1 | 1 |
| K · 완료 | random_drop | 0 | 0 | 1 | 1 |

CPU에서 LightGCN이 epoch당 약 5분으로 느려, E의 uniform_prune × SASRec은 별도 묶음 G로, D의 repeat_add × SASRec은 별도 묶음 H로, C의 random_add × SASRec은 별도 묶음 I로, F의 coserec × SASRec은 별도 묶음 J로 분리했습니다. B의 random_drop × SASRec은 K로, A의 baseline × SASRec은 L로 분리했습니다. 기법별 수렴 속도 차이로 종료 시간이 같지는 않을 수 있습니다. baseline BPR은 완료됐고 A의 LightGCN은 진행 중이며 재시작하지 않습니다. 이전 6회씩의 배분은 폐기하고 아래 새 배분을 사용합니다.

```bash
# 현재 세션 A는 이미 실행 중이므로 추가 기동하지 않습니다.
python experiments/baby_products/run_experiments.py --shard A --device cpu
# 각각 서로 다른 새 머신에서 B/C/D/E/F/G/H/I/J/K/L 중 하나만 지정합니다.
python experiments/baby_products/run_experiments.py --shard B --device cpu
```

`--dry-run`으로 해당 묶음의 작업 수(A–F=2, G–L=1)를 확인합니다. 모든 세션은 seed 1, 동일 데이터·예산·설정을 사용합니다. `uniform_augmentation`은 `random_add`의 별칭으로 별도 학습하지 않습니다. 결과는 머신마다 `runs/baby_products/results/`에 저장하고 마지막에 열두 작업의 18개 결과를 합칩니다.

`--methods`와 `--backbones`로 직접 조건을 지정할 수도 있습니다. 동일 출력 경로에 실행 큐를 중복 기동하지 마세요. 성공적으로 평가된 조건은 건너뛰며, 미완료 학습은 재실행 시 처음부터 시작합니다.

## 검증 및 진행 상태

- 공유 테스트와 새 메서드 체크를 합쳐 118개 통과했습니다.
- 데이터 분할, 편집 예산, held-out 제외와 random_add/augmentation 입력 동일성을 확인했습니다.
- 현재 클라우드는 CPU 4코어, 메모리 32GB이며 GPU는 없습니다. 다른 머신의 CUDA 환경은 `--device cuda`로 선택할 수 있으나 여기서는 검증하지 않았습니다.
- 2026-11-14 기준 기존 클라우드의 baseline BPR은 완료됐고 LightGCN이 진행 중이며 전체 학습 성능 표는 아직 없습니다. 실측 학습은 epoch당 약 13~14초, 전체 검증은 약 114초였습니다. 다른 백본의 총시간은 아직 측정하지 않았습니다.
- 세션 D(CPU 4코어, RAM 15GB, GPU 없음): repeat_add BPR·LightGCN 완료. 결과는 [results/session_D](results/session_D/README.md)에 있습니다. test NDCG@20은 BPR 0.0129(최적 epoch 14), LightGCN 0.0146(최적 epoch 54)입니다. 걸린 시간은 BPR 약 40분, LightGCN 약 8시간 47분입니다. BPR은 epoch당 약 25초에 4코어를 거의 다 썼습니다. LightGCN은 epoch당 약 5~8분이 걸렸고, 희소 행렬곱 때문에 CPU를 약 2코어분만 썼습니다. 5 epoch마다 하는 검증은 약 2.5분입니다.
- 세션 F(CPU 4코어, RAM 15GB, GPU 없음): coserec(insert 전용) BPR·LightGCN 완료. 결과는 [results/session_F](results/session_F/README.md)에 있습니다. test NDCG@20은 BPR 0.0130(최적 epoch 14), LightGCN 0.0149(최적 epoch 44)입니다. 걸린 시간은 BPR 약 42분, LightGCN 약 9시간 2분입니다. sub_frac=0.5로 얻은 이전 결과는 무효이며 집계에 쓰지 않습니다. coserec × SASRec은 세션 J로 넘겼습니다.
- 작업 L(CPU 4코어, RAM 15GB, GPU 없음): baseline SASRec 완료. 결과는 [results/session_L](results/session_L/README.md)에 있습니다. test NDCG@20은 0.0262(최적 epoch 9, valid NDCG@20 0.0272)이고, epoch 34에서 조기 종료됐습니다. jemalloc 적용 후 epoch당 약 13~15분, 검증은 약 25초였고 전체 약 8시간 26분 걸렸습니다. glibc malloc에서는 page fault 때문에 epoch당 약 21분이 걸려 epoch 2에서 jemalloc으로 재시작했습니다.
- 세션 H(CPU 4코어, RAM 15GB, GPU 없음): repeat_add SASRec 완료. 결과는 [results/session_H](results/session_H/README.md)에 있습니다. test NDCG@20은 0.0262(최적 epoch 24, valid 0.0251)이고 epoch 49에서 조기 종료됐습니다. glibc malloc으로는 epoch당 약 27분이었고, jemalloc(`oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`)으로 바꾼 뒤 약 15~18분이 됐습니다. 재시작 후 전체 약 13.5시간이 걸렸습니다.
- 작업 K(CPU 4코어, RAM 15GB, GPU 없음): random_drop SASRec 완료. 결과는 [results/session_K](results/session_K/README.md)에 있습니다. test NDCG@20은 0.0253(최적 epoch 9, valid 0.0258)이고 epoch 34에서 조기 종료됐습니다. jemalloc 설정으로 epoch당 약 13~15분, 검증은 약 27초였고 전체 약 8시간 8분 걸렸습니다. top-50 추천과 편집된 train은 `outputs/`에 분할 압축으로 들어 있고, 가중치는 올리지 않았습니다.
- 기존 클라우드 작업은 `/workspace/experiments/baby_products`의 실행 큐를 사용합니다. 이 README의 새 큐를 같은 머신에서 추가 기동하면 중복 학습이 됩니다. 진행 중인 모델 학습은 재시작하지 않고 유지했으며, 후속 큐만 A 묶음 BPR·LightGCN 2회로 제한했습니다.

## 작업 L 추가 · baseline SASRec 이전

현재 A 세션에서는 SASRec을 실행하지 않습니다. baseline BPR은 완료됐고 LightGCN은 유지합니다. baseline SASRec 한 건은 [작업 L 가이드](TASK_L.md)에 따라 별도 세션에서 `python experiments/baby_products/run_experiments.py --shard L --device cpu`로 실행합니다. L의 dry-run은 baseline SASRec 한 건만 출력해야 합니다. G·H·I·J 등 다른 세션의 기존 배분은 보존합니다.

B의 random_drop × SASRec은 별도 작업 K로 이관했습니다. B는 BPR·LightGCN 2회만 담당합니다. 이미 실행 중인 B 큐는 SASRec 진입을 막고 진행 중인 LightGCN 학습·추천·평가를 유지해야 합니다. 실행 중인 Python은 파일 수정만으로 배분이 바뀌지 않습니다.
