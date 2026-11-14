# 새 Codex 세션용 작업 지시서

두 개의 **독립 클라우드 머신**에 아래 B/C 지시문을 하나씩 전달합니다. 같은 머신에 채팅만 추가하면 CPU를 공유합니다. 기존 세션 A는 이미 학습 중이므로 중복 실행하지 않습니다. 세션마다 현재 CPU/GPU와 프로세스를 확인하고, 자원을 공유하는 환경이면 먼저 기존 작업 여부를 확인하세요.

## 세션 B에 복사할 지시문

> Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation 저장소의 `youngmin` 브랜치에서 작업해줘. `experiments/baby_products/NEW_SESSION.md`와 README를 읽고 Baby Products의 **shard B만** 실행해. 담당은 random_add와 repeat_add 각각 BPR·LightGCN·SASRec, seed 1로 총 6회야. A와 C, uniform_augmentation, LLaRD, LLMRec은 실행하지 마. 독립 머신의 기존 환경과 파일을 확인하고, 준비 스크립트로 데이터를 준비한 뒤 dry-run이 정확히 6개인지 확인해. 학습 설정과 데이터는 가이드 그대로 유지해. 가능하면 기존 CUDA 환경을 쓰고, 없으면 CPU로 진행해. 시작만 하고 성공이라고 하지 말고 학습·추천 생성·평가 상태와 실패 로그를 구분해 보고해. 완료된 CSV와 상태/로그를 보존해서 원래 세션으로 전달할 수 있게 해줘.

## 세션 C에 복사할 지시문

> Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation 저장소의 `youngmin` 브랜치에서 작업해줘. `experiments/baby_products/NEW_SESSION.md`와 README를 읽고 Baby Products의 **shard C만** 실행해. 담당은 uniform_prune과 coserec 각각 BPR·LightGCN·SASRec, seed 1로 총 6회야. A와 B, uniform_augmentation, LLaRD, LLMRec은 실행하지 마. 독립 머신의 기존 환경과 파일을 확인하고, 준비 스크립트로 데이터를 준비한 뒤 dry-run이 정확히 6개인지 확인해. 학습 설정과 데이터는 가이드 그대로 유지해. 가능하면 기존 CUDA 환경을 쓰고, 없으면 CPU로 진행해. 시작만 하고 성공이라고 하지 말고 학습·추천 생성·평가 상태와 실패 로그를 구분해 보고해. 완료된 CSV와 상태/로그를 보존해서 원래 세션으로 전달할 수 있게 해줘.

## 1. 브랜치와 기존 파일 확인

기존 `/workspace/Benchmarking-Cleaning-and-Augmentation` 체크아웃을 사용합니다. 각 클라우드 작업은 이미 격리되어 있으므로 worktree를 만들지 않습니다.

```bash
cd /workspace/Benchmarking-Cleaning-and-Augmentation
git status --short
git fetch origin youngmin
git branch --show-current
```

사용자 변경이 없으면 `git switch youngmin`으로 전환합니다. 로컬 브랜치가 없으면 `git switch -c youngmin --track origin/youngmin`을 사용합니다. 로컬 브랜치가 원격보다 뒤에 있으면 변경을 확인한 뒤 `git merge --ff-only origin/youngmin`을 사용합니다. 강제 reset/checkout, 사용자 파일 덮어쓰기는 하지 않습니다. 예전 브랜치명 `method/uniform-augmentation` 대신 `youngmin`을 사용합니다.

## 2. Python 환경

게시된 환경에서 `/workspace/venvs/recsys/bin/python`이 있으면 먼저 기존 환경을 재사용합니다.

```bash
source /workspace/venvs/recsys/bin/activate
export PYTHONDONTWRITEBYTECODE=1
export UV_CACHE_DIR=/workspace/.cache/uv
export MPLCONFIGDIR=/workspace/.cache/matplotlib
python -c "import torch, pandas, numpy, scipy; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

이 환경이 없는 새 머신에서는 Python 3.12로 다음 CPU 설치 절차를 사용할 수 있습니다. CUDA가 제공되는 머신에서는 머신에 맞는 기존 PyTorch를 우선 재사용합니다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt --no-deps
python -m pip install -r requirements-runtime.txt
```

RecBole 1.2.1의 사용하지 않는 legacy Ray 의존성 때문에 첫 requirements 설치의 `--no-deps`는 필수입니다. TLS/패키지 검증은 끄지 않습니다. CPU 기본 큐는 프로세스당 4스레드이며 병렬 학습은 하지 않습니다.

## 3. 데이터와 기법 준비

```bash
python experiments/baby_products/prepare.py
python experiments/baby_products/apply_methods.py
```

공식 5-core leave-last-out 분할을 사용하며 다시 임의 분할하거나 샘플링하지 않습니다. 예상값은 사용자 150,777명, 상품 36,013개, train 939,529건, valid/test 각각 150,777건입니다. 예산은 46,976 edits, seed는 1입니다. 인기도는 원본 train에서 고정합니다. `sources.json`의 커밋을 추출하므로 원본 메서드 소스를 임의로 최신 버전으로 바꾸지 않습니다.

필요한 도메인은 `mcauleylab.ucsd.edu`와 GitHub입니다. 403이 발생하면 네트워크 정책을 확인하고 허용 설정을 요청하세요. HTML 오류 페이지를 데이터로 사용하지 않습니다. 준비 단계가 여섯 조건의 편집 파일을 모두 만드는 것은 정상이며, 실제 학습은 선택한 shard만 실행합니다.

## 4. 정확히 6개만 학습

세션 B:

```bash
python experiments/baby_products/run_experiments.py --shard B --dry-run
nohup python -u experiments/baby_products/run_experiments.py --shard B --device cpu \
  > runs/baby_products/queue-B.log 2>&1 < /dev/null &
echo $!
```

세션 C:

```bash
python experiments/baby_products/run_experiments.py --shard C --dry-run
nohup python -u experiments/baby_products/run_experiments.py --shard C --device cpu \
  > runs/baby_products/queue-C.log 2>&1 < /dev/null &
echo $!
```

**하나의 세션에서 B/C 명령을 모두 실행하지 않습니다.** CUDA를 실제로 사용할 수 있고 올바른 PyTorch가 설치되어 있으면 시작 전에 `--device cuda`로 바꿀 수 있습니다. Apple MPS는 검증하지 않았습니다. `--shard`를 생략하면 기본값 A이므로 반드시 B 또는 C를 명시합니다. `--shard all`도 사용하지 않습니다.

| shard | 방법 | 백본별 개수 | 총 학습 |
|---|---|---|---:|
| A (기존 세션) | baseline, random_drop | BPR 2 / LightGCN 2 / SASRec 2 | 6 |
| B | random_add, repeat_add | BPR 2 / LightGCN 2 / SASRec 2 | 6 |
| C | uniform_prune, coserec | BPR 2 / LightGCN 2 / SASRec 2 | 6 |

최대 300 epochs, 5 epochs마다 검증, stopping_step=4, valid NDCG@20 기준 최적 체크포인트 선택, top-50 추천 및 K=10/20/50 평가입니다. 시간을 줄이려고 epochs, 임베딩 크기, early stopping, 후보 상품 집합 등을 임의로 축소하지 않습니다. `uniform_augmentation`은 random_add와 동일해 별도 학습하지 않습니다.

## 5. 진행 확인과 결과 전달

```bash
cat runs/baby_products/training-status.json
tail -n 30 runs/baby_products/queue-B.log  # C에서는 queue-C.log
ls runs/baby_products/results/
```

개별 학습 로그는 `runs/baby_products/logs/`에 있습니다. 프로세스가 존재하는 것만으로 완료가 아닙니다. `training-status.json`의 해당 6개가 모두 `completed`이고, 각 run에 `topk.csv`와 지표 CSV가 생성되고 평가가 성공해야 완료입니다. 실패하면 원인 로그를 조사하고 보고합니다. 성공한 run은 재실행 시 건너뛰지만 미완료 모델 학습은 처음부터 다시 시작하므로 실행 중인 큐를 중복 기동하지 않습니다.

완료 후 shard 이름, 실행 커밋(`git rev-parse HEAD`), 하드웨어, 6개 조건의 상태, `results/`의 6개 지표 CSV, `training-status.json`, 관련 로그를 원래 세션에 전달합니다. 파일 전달에는 플랫폼이 지원하는 아티팩트/공유 경로를 사용하며 다른 머신의 로컬 파일이 자동 공유된다고 가정하지 않습니다. CSV는 방법·백본·seed 기준으로 합치고 중복 행을 확인합니다. 데이터와 체크포인트는 별도 요청 없이 Git에 커밋하지 않습니다.
