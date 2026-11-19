# 작업 J · seed 3 — Baby Products coserec(insert-only) × SASRec 1회

잠긴 18회 감사(seed 1) **밖의 추가 seed 실험**입니다. seed 2는 세션 J 머신이 따로 실행하므로 이 세션은 **seed 3 한 건만** 담당합니다.

## 새 세션에 복사할 지시문

> Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation 저장소의 `youngmin` 최신 브랜치에서 작업해줘. `experiments/baby_products/TASK_J_SEED3.md`, `NEW_SESSION.md`, README를 읽고 Baby Products의 **coserec(증강만, insert-only) × SASRec, seed 3 한 건만** 실행해. seed 1은 이미 끝났고 seed 2는 다른 머신이 실행 중이니 둘 다 실행하지 마. 다른 shard, 다른 백본·기법, LLaRD, LLMRec도 실행하지 마. 독립 머신인지와 기존 프로세스·파일을 확인하고, 데이터 준비 후 `apply_methods.py --seed 3 --methods coserec`로 편집본을 만들어 `runs/baby_products/interventions/coserec-s3/manifest.json`이 `"operator": "insert"`, `"sub_frac": 0.0`, `n_edits_actual`=`budget_requested`=46976, `n_train_after`=986505인지 확인해(아니면 학습하지 말고 보고). 통과하면 `run_experiments.py --shard J --seed 3 --device cpu`로 학습해. 설정·데이터·예산(5%)은 가이드 그대로이고 축소하지 마. 학습·추천(score) 생성·평가 성공 여부와 실패 로그를 각각 따로 보고하고, 로그에 `COMPLETED coserec-5pct-SASRec-s3`가 있을 때만 완료로 취급해. 결과는 `experiments/baby_products/results/extension_J_seed3/`에 `extension_A_seed3`와 같은 레이아웃(`<run>.log.txt`, `.manifest.json`, `.metrics.csv`, `.resolved_config.json`, `status.json`)으로 저장하고, 편집 train SHA-256과 실행 환경(torch 버전, 하드웨어, 커밋)을 함께 기록해 `youngmin`에 강제 푸시 없이(fetch → rebase → push 재시도) 올려줘. 가중치와 데이터는 커밋하지 마.

## 실행 순서

```bash
cd /workspace/Benchmarking-Cleaning-and-Augmentation      # 기존 체크아웃 사용, 강제 reset 금지
git fetch origin youngmin && git status --short
# 환경: NEW_SESSION.md 1~3단계. CPU torch는 2.15.0+cpu(download.pytorch.org)를 쓰면 seed 2와 빌드가 같아진다.
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2      # 속도만 영향, 결과 영향 없음(없으면 libjemalloc2 설치)
export MALLOC_CONF="oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1"

python experiments/baby_products/prepare.py
python experiments/baby_products/apply_methods.py --seed 3 --methods coserec
python experiments/baby_products/run_experiments.py --shard J --seed 3 --dry-run   # 정확히 1개(coserec SASRec seed=3)인지 확인
nohup python -u experiments/baby_products/run_experiments.py --shard J --seed 3 --device cpu \
  > runs/baby_products/queue-J-s3.log 2>&1 < /dev/null &
```

## 주의

- 학습은 재개되지 않습니다. 컨테이너가 재시작되면 같은 명령으로 처음부터 다시 시작하고, 이전 시도의 로그는 `*.attempt1-*` 이름으로 보존하세요. 같은 seed는 같은 수치를 재현합니다.
- CPU 4코어 기준 epoch당 약 13~15분, 전체 약 8~13시간입니다. 컨테이너가 유휴로 회수되지 않도록 완료 대기 작업을 백그라운드로 걸어두세요.
- 조기 종료·검증 설정은 `config/sasrec.yaml` 그대로(최대 300 epoch, eval_step 5, valid NDCG@20 기준)입니다.
- seed 3의 coserec 편집은 seed 1과 다른 편집본이므로 편집 train SHA-256이 다른 것이 정상입니다.
- 결과는 `results/extension_J_seed3/`에만 쓰고 `results/session_J/`(seed 1)와 `extension_J_seed2/`(다른 머신)는 건드리지 않습니다.
