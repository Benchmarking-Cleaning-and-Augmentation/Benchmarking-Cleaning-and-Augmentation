# 새 Codex 세션용 작업 지시서 · B~F 및 작업 L

총 18회 학습은 A 2회 + B~F 각각 3회 + L 1회로 배분합니다. 기존 세션 A는 baseline BPR·LightGCN만 담당합니다. baseline SASRec은 [작업 L](TASK_L.md)로 이동했으며 A에서 실행하지 않습니다. B~F의 배분은 그대로입니다. 같은 머신에 채팅만 추가하면 CPU를 공유합니다.

| 세션 | 기법 | 백본 | 학습 수 |
|---|---|---|---:|
| A · 기존 | baseline | BPR, LightGCN | 2 |
| L · 별도 | baseline | SASRec | 1 |
| B | random_drop | BPR, LightGCN, SASRec | 3 |
| C | random_add | BPR, LightGCN, SASRec | 3 |
| D | repeat_add | BPR, LightGCN, SASRec | 3 |
| E | uniform_prune | BPR, LightGCN, SASRec | 3 |
| F | coserec | BPR, LightGCN, SASRec | 3 |

새 세션마다 해당 지시문 하나만 전달합니다. 아직 새 세션들이 생성되거나 실행되었다고 가정하지 않습니다. L을 맡은 세션은 이 문서의 B~F용 3회 지시 대신 [TASK_L.md](TASK_L.md)의 1회 지시를 따릅니다.

## 세션 B에 복사할 지시문

> Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation 저장소의 `youngmin` 최신 브랜치에서 작업해줘. `experiments/baby_products/NEW_SESSION.md`와 README를 읽고 Baby Products의 **shard B만** 실행해. 담당은 **random_drop × BPR·LightGCN·SASRec**, seed 1, 총 **3회**야. 다른 shard나 uniform_augmentation, LLaRD, LLMRec은 실행하지 마. 독립 머신인지와 기존 프로세스·파일을 확인하고 준비 스크립트로 데이터를 준비한 뒤 `--shard B --dry-run`이 정확히 3개인지 확인해. 설정과 데이터는 가이드 그대로 유지해. 기존 CUDA가 실제로 사용 가능하면 쓰고 없으면 CPU로 진행해. 학습·추천 생성·평가 성공 여부와 실패 로그를 구분해 보고하고, 완료 CSV 3개와 상태·로그를 보존해서 원래 세션에 전달할 수 있게 해줘.

## 세션 C에 복사할 지시문

> Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation 저장소의 `youngmin` 최신 브랜치에서 작업해줘. `experiments/baby_products/NEW_SESSION.md`와 README를 읽고 Baby Products의 **shard C만** 실행해. 담당은 **random_add × BPR·LightGCN·SASRec**, seed 1, 총 **3회**야. 다른 shard나 uniform_augmentation, LLaRD, LLMRec은 실행하지 마. 독립 머신인지와 기존 프로세스·파일을 확인하고 준비 스크립트로 데이터를 준비한 뒤 `--shard C --dry-run`이 정확히 3개인지 확인해. 설정과 데이터는 가이드 그대로 유지해. 기존 CUDA가 실제로 사용 가능하면 쓰고 없으면 CPU로 진행해. 학습·추천 생성·평가 성공 여부와 실패 로그를 구분해 보고하고, 완료 CSV 3개와 상태·로그를 보존해서 원래 세션에 전달할 수 있게 해줘.

## 세션 D에 복사할 지시문

> Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation 저장소의 `youngmin` 최신 브랜치에서 작업해줘. `experiments/baby_products/NEW_SESSION.md`와 README를 읽고 Baby Products의 **shard D만** 실행해. 담당은 **repeat_add × BPR·LightGCN·SASRec**, seed 1, 총 **3회**야. 다른 shard나 uniform_augmentation, LLaRD, LLMRec은 실행하지 마. 독립 머신인지와 기존 프로세스·파일을 확인하고 준비 스크립트로 데이터를 준비한 뒤 `--shard D --dry-run`이 정확히 3개인지 확인해. 설정과 데이터는 가이드 그대로 유지해. 기존 CUDA가 실제로 사용 가능하면 쓰고 없으면 CPU로 진행해. 학습·추천 생성·평가 성공 여부와 실패 로그를 구분해 보고하고, 완료 CSV 3개와 상태·로그를 보존해서 원래 세션에 전달할 수 있게 해줘.

## 세션 E에 복사할 지시문

> Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation 저장소의 `youngmin` 최신 브랜치에서 작업해줘. `experiments/baby_products/NEW_SESSION.md`와 README를 읽고 Baby Products의 **shard E만** 실행해. 담당은 **uniform_prune × BPR·LightGCN·SASRec**, seed 1, 총 **3회**야. 다른 shard나 uniform_augmentation, LLaRD, LLMRec은 실행하지 마. 독립 머신인지와 기존 프로세스·파일을 확인하고 준비 스크립트로 데이터를 준비한 뒤 `--shard E --dry-run`이 정확히 3개인지 확인해. 설정과 데이터는 가이드 그대로 유지해. 기존 CUDA가 실제로 사용 가능하면 쓰고 없으면 CPU로 진행해. 학습·추천 생성·평가 성공 여부와 실패 로그를 구분해 보고하고, 완료 CSV 3개와 상태·로그를 보존해서 원래 세션에 전달할 수 있게 해줘.

## 세션 F에 복사할 지시문

> Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation 저장소의 `youngmin` 최신 브랜치에서 작업해줘. `experiments/baby_products/NEW_SESSION.md`와 README를 읽고 Baby Products의 **shard F만** 실행해. 담당은 **coserec × BPR·LightGCN·SASRec**, seed 1, 총 **3회**야. 다른 shard나 uniform_augmentation, LLaRD, LLMRec은 실행하지 마. 독립 머신인지와 기존 프로세스·파일을 확인하고 준비 스크립트로 데이터를 준비한 뒤 `--shard F --dry-run`이 정확히 3개인지 확인해. 설정과 데이터는 가이드 그대로 유지해. 기존 CUDA가 실제로 사용 가능하면 쓰고 없으면 CPU로 진행해. 학습·추천 생성·평가 성공 여부와 실패 로그를 구분해 보고하고, 완료 CSV 3개와 상태·로그를 보존해서 원래 세션에 전달할 수 있게 해줘.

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

## 4. 해당 세션의 3개만 학습

아래 `SHARD=B`를 자신의 세션 문자 B/C/D/E/F 중 하나로 지정합니다. A는 기존 세션이 실행 중이므로 새 세션에서 사용하지 않습니다. 준비가 끝난 후 저장소 루트에서 실행합니다.

```bash
SHARD=B  # 담당 세션에 맞춰 C/D/E/F 중 하나로 변경
python experiments/baby_products/run_experiments.py --shard "$SHARD" --dry-run
nohup python -u experiments/baby_products/run_experiments.py --shard "$SHARD" --device cpu \
  > "runs/baby_products/queue-$SHARD.log" 2>&1 < /dev/null &
echo $!
```

한 머신에 여러 shard를 실행하지 않습니다. 실제 CUDA가 사용 가능하고 맞는 PyTorch가 설치된 경우 시작 전에 `--device cuda`를 선택할 수 있습니다. Apple MPS는 검증하지 않았습니다. `--shard`를 생략하면 A이므로 반드시 자신의 B/C/D/E/F를 명시합니다. `--shard all`은 사용하지 않습니다.

최대 300 epochs, 5 epochs마다 검증, stopping_step=4, valid NDCG@20 기준 최적 체크포인트 선택, top-50 추천 및 K=10/20/50 평가입니다. 시간을 줄이려고 epochs, 임베딩 크기, early stopping, 후보 상품 집합 등을 임의로 축소하지 않습니다. `uniform_augmentation`은 random_add와 동일해 별도 학습하지 않습니다.

## 5. 진행 확인과 결과 전달

```bash
cat runs/baby_products/training-status.json
tail -n 30 "runs/baby_products/queue-$SHARD.log"
ls runs/baby_products/results/
```

상태 파일의 `planned_training_runs`가 3인지 확인합니다. 개별 로그는 `runs/baby_products/logs/`에 있습니다. 프로세스가 존재하는 것만으로 완료가 아닙니다. 해당 3개가 모두 `completed`이고, run별 `topk.csv` 및 지표 CSV가 생성되고 평가가 성공해야 완료입니다. 실패하면 원인 로그를 조사하고 보고합니다. 성공한 run은 재실행 시 건너뛰지만 미완료 모델 학습은 처음부터 다시 시작하므로 실행 중인 큐를 중복 기동하지 않습니다.

완료 후 shard, 실행 커밋(`git rev-parse HEAD`), 하드웨어, 3개 조건의 상태, `results/`의 지표 CSV 3개, `training-status.json`, 관련 로그를 원래 세션에 전달합니다. 파일 전달에는 플랫폼이 지원하는 아티팩트/공유 경로를 사용하며 다른 머신의 로컬 파일이 자동 공유된다고 가정하지 않습니다. 총 18개 조건을 방법·백본·seed 기준으로 합치고 중복을 확인합니다. 데이터·체크포인트는 별도 요청 없이 Git에 커밋하지 않습니다.

이전 6회 배분 가이드로 이미 작업을 시작한 세션이 있다면 새 큐를 추가 기동하기 전에 기존 담당·프로세스·완료 결과를 확인하고 새 3회 배분과 충돌을 해소해야 합니다. 기존 모델을 무조건 중단하거나 다시 학습하지 않습니다.
