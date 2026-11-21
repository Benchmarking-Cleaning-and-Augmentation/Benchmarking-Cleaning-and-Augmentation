# 작업 I · seed 3 — Baby Products random_add × SASRec 1회

잠긴 18회 감사(seed 1) **밖의 추가 seed 실험**입니다. seed 1은 끝났고, seed 2는 세션 I 머신이 따로 실행 중이므로 이 세션은 **seed 3 한 건만** 담당합니다. 세션 I 머신의 체인은 seed 3을 실행하지 않도록 바꿨습니다(중복 학습 방지).

## 새 세션에 복사할 지시문

> Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation 저장소의 `youngmin` 최신 브랜치에서 작업해줘. `experiments/baby_products/TASK_I_SEED3.md`, `NEW_SESSION.md`, README를 읽고 Baby Products의 **random_add × SASRec, seed 3 한 건만** 실행해. seed 1은 이미 끝났고 seed 2는 다른 머신이 실행 중이니 둘 다 실행하지 마. 다른 shard, 다른 백본·기법, KuaiRand-Pure, LLaRD, LLMRec도 실행하지 마. 독립 머신인지와 기존 프로세스·파일을 확인하고, 데이터 준비 후 `apply_methods.py --seed 3 --methods random_add`로 편집본을 만들어 `runs/baby_products/interventions/random_add-s3/manifest.json`의 `seed`=3, `n_edits_actual`=`budget_requested`=46976, `n_train_after`=986505인지 확인해(아니면 학습하지 말고 보고). 통과하면 `run_experiments.py --shard I --seed 3 --device cpu`로 학습해. 설정·데이터·예산(5%)은 가이드 그대로이고 축소하지 마. 학습·추천(score) 생성·평가 성공 여부와 실패 로그를 각각 따로 보고하고, 로그에 `COMPLETED random_add-5pct-SASRec-s3`가 있을 때만 완료로 취급해. 결과는 `experiments/baby_products/results/extension_I_seed3/`에 `extension_L_seed3`·`extension_A_seed3`와 같은 레이아웃(`<run>.log.txt`, `.manifest.json`, `.metrics.csv`, `.resolved_config.json`, `status.json`)으로 저장하고, 편집 train SHA-256과 실행 환경(torch 버전, 하드웨어, 커밋)을 함께 기록해 `youngmin`에 강제 푸시 없이(fetch → merge 또는 rebase → push 재시도) 올려줘. 가중치와 데이터는 커밋하지 마.

## 실행 순서

```bash
cd /workspace/Benchmarking-Cleaning-and-Augmentation      # 기존 체크아웃 사용, 강제 reset 금지
git fetch origin youngmin && git status --short
# 환경: NEW_SESSION.md 1~3단계. CPU torch는 2.15.0+cpu(download.pytorch.org)를 쓰면 세션 I의 seed 2와 빌드가 같아진다.
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2      # 속도만 영향, 결과 영향 없음(없으면 libjemalloc2 설치)
export MALLOC_CONF="oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1"

python experiments/baby_products/prepare.py
python experiments/baby_products/apply_methods.py --seed 3 --methods random_add
python experiments/baby_products/run_experiments.py --shard I --seed 3 --dry-run   # 정확히 1개(random_add SASRec seed=3)인지 확인
nohup python -u experiments/baby_products/run_experiments.py --shard I --seed 3 --device cpu \
  > runs/baby_products/queue-I-s3.log 2>&1 < /dev/null &
```

## 주의

- 학습은 재개되지 않습니다. 컨테이너가 재시작되면 같은 명령으로 처음부터 다시 시작하고, 이전 시도의 로그는 `*.attempt1-*` 이름으로 보존하세요. 같은 seed는 같은 수치를 재현합니다(세션 I의 seed 2 재시작에서 epoch별 loss·검증 점수가 소수점 아래까지 일치함을 확인).
- CPU 4코어 기준 epoch당 약 15~17분입니다. seed 2는 epoch 100을 넘어서도 검증 점수가 천천히 오르고 있어서, 조기 종료가 언제 걸릴지 알 수 없고 하루 가까이 걸릴 수 있습니다. 컨테이너가 유휴로 회수되지 않도록 완료 대기 작업을 백그라운드로 걸어두세요.
- 조기 종료·검증 설정은 `config/sasrec.yaml` 그대로(최대 300 epoch, eval_step 5, valid NDCG@20 기준)입니다.
- 이 `--seed 3`은 random_add 편집 추출 seed와 백본 seed를 **함께** 바꿉니다(세션 C의 Baby 확장과 같은 규칙). seed 3의 편집본은 seed 1·2와 다르므로 편집 train SHA-256이 다른 것이 정상입니다. KuaiRand-Pure 확장(편집 고정, 학습 seed만 변경)과는 규칙이 다르므로 한 표에 섞지 않습니다.
- 결과는 `results/extension_I_seed3/`에만 쓰고 `results/session_I/`(seed 1)와 `results/extension_I_seed2/`(세션 I 머신)는 건드리지 않습니다.
- 편집 확인용 예상값: 원본 train 939,529건 + 합성 46,976건 = 986,505건.
