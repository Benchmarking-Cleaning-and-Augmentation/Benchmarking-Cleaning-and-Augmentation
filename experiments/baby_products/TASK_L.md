# 작업 L · Baby Products baseline SASRec 1회

## 새 세션에 복사할 지시문

> Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation 저장소의 `youngmin` 최신 브랜치에서 작업 L을 수행해줘. `experiments/baby_products/TASK_L.md`를 읽고 **Baby Products baseline SASRec, seed 1 한 건만** 실행해. 기존 세션 A가 BPR과 LightGCN을 담당하므로 둘은 실행하지 마. 기존 독립 클라우드 머신의 파일과 프로세스를 확인하고, 가이드대로 데이터를 준비한 뒤 `--shard L --dry-run`이 baseline SASRec 1개인지 확인해. epochs나 후보 상품을 축소하지 말고 기존 설정을 그대로 사용해. CUDA가 실제 사용 가능하면 쓰고 없으면 CPU로 진행해. 학습·추천 생성·평가까지 완료한 CSV와 상태·로그를 보존해 원래 세션으로 전달할 수 있게 해줘. 다른 shard와 LLaRD·LLMRec·uniform_augmentation은 실행하지 마.

## 실행 순서

`youngmin`의 최신 커밋을 사용합니다. 기존 체크아웃과 사용자 변경을 보존하고 강제 reset은 하지 않습니다. Python 3.12 환경 및 설치 명령은 [NEW_SESSION.md의 1~3단계](NEW_SESSION.md)를 따릅니다. 게시된 환경에서는 다음 Python 환경을 우선 재사용합니다.

```bash
cd /workspace/Benchmarking-Cleaning-and-Augmentation
source /workspace/venvs/recsys/bin/activate
export PYTHONDONTWRITEBYTECODE=1
export UV_CACHE_DIR=/workspace/.cache/uv
export MPLCONFIGDIR=/workspace/.cache/matplotlib
python experiments/baby_products/prepare.py
python experiments/baby_products/apply_methods.py
python experiments/baby_products/run_experiments.py --shard L --dry-run
```

마지막 명령은 정확히 다음 한 줄을 출력해야 합니다.

```text
baseline SASRec seed=1 budget=5% device=cpu
```

이 출력의 budget=5%는 전체 실험의 공통 편집 예산 표기입니다. baseline 자체는 편집하지 않아 실제 편집 수는 0입니다.

```bash
nohup python -u experiments/baby_products/run_experiments.py --shard L --device cpu \
  > runs/baby_products/queue-L.log 2>&1 < /dev/null &
echo $!
```

실제 CUDA가 사용 가능하고 맞는 PyTorch가 설치되어 있으면 `--device cuda`를 사용합니다. `--shard`를 생략하면 A가 선택되므로 반드시 L을 명시합니다. `--backbones`나 `--methods`로 다른 조건을 추가하지 않습니다. 기존 A 세션에서 이 명령을 추가 기동하지 않습니다.

공식 5-core leave-last-out 분할(train 939,529 / valid 150,777 / test 150,777), seed 1, `config/sasrec.yaml`, 최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 기준 모델 선택, top-50 추천, K=10/20/50 평가를 유지합니다. 준비 단계에서 다른 기법의 편집 데이터를 생성하더라도 학습은 baseline SASRec 1회뿐입니다.

## 완료 확인과 전달

`runs/baby_products/training-status.json`의 `planned_training_runs`는 1, `selected_methods`는 baseline, `selected_backbones`는 SASRec이어야 합니다. 완료 시 `baseline-0-SASRec-s1`이 `completed`인지 확인하고, 다음을 원래 세션에 전달합니다.

- `runs/baby_products/results/baseline-0-SASRec-s1.csv`
- `runs/baby_products/training-status.json`
- `runs/baby_products/logs/baseline-0-SASRec-s1.log`
- 실행 커밋과 실제 사용 하드웨어

프로세스 시작이나 체크포인트 생성만으로 완료라고 보고하지 않습니다. 실패하면 로그와 원인을 보고하고, 미완료 재실행은 학습을 처음부터 시작함에 유의합니다. 데이터와 체크포인트는 Git에 커밋하지 않습니다.
