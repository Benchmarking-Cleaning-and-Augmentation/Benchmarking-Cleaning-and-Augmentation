# 다른 세션에 복사할 지시문 · Baby Products H 추가 seed (seed 2, 3)

> `Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation`의 `youngmin` 최신 브랜치에서 작업해줘. **Baby Products의 repeat_add × SASRec을 seed 2, seed 3으로 추가 학습**하는 작업이야(총 2회, 순차 실행). seed 1(세션 H, `experiments/baby_products/results/session_H/`)은 이미 끝난 결과라 다시 돌리거나 덮어쓰지 마. 다른 shard·기법·백본, KuaiRand-Pure, uniform_augmentation, LLaRD, LLMRec은 실행하지 마. `experiments/baby_products/extra_seeds/` 아래의 baseline 전용 실행기도 쓰지 마.
>
> **먼저 읽을 것:** `experiments/baby_products/NEW_SESSION.md`(환경·데이터 준비 §2~3), `experiments/baby_products/README.md`, 같은 방식의 선례인 `experiments/baby_products/results/session_C_extra_seeds/README.md`와 `session_E_extra_seeds/README.md`, 비교 기준인 `experiments/baby_products/results/session_H/README.md`.
>
> **1. 환경 확인:** 독립 머신인지, CPU·RAM·디스크, 이미 도는 학습 프로세스가 없는지 확인해. 같은 머신에 큐를 두 개 띄우지 마. CUDA가 실제로 쓸 수 있으면 `--device cuda`, 아니면 CPU(4스레드)야. CPU 전용 PyTorch 주소(`download.pytorch.org`)가 막히면 PyPI의 torch로 설치해도 돼(가이드 §2). TLS 검증은 끄지 마.
>
> **2. 데이터·편집 준비:** 가이드대로 `python experiments/baby_products/prepare.py`를 실행해(사용자 150,777명, 상품 36,013개, train 939,529건 확인). 그다음 seed별 편집을 만들어. `python experiments/baby_products/apply_methods.py --seed 2 --methods repeat_add` 와 `--seed 3`. 편집은 기존 `yunji@2749d9c`의 repeat_add이고 예산은 46,976건(5%)이며, 각 `train_edited`는 train 986,505건이어야 해. **이 추가 seed에서는 편집 seed와 백본 seed가 함께 바뀌어**(C·E의 추가 seed와 같은 방식). 설정·데이터·예산·코드는 seed 1과 그대로 유지하고 epochs·early stopping 등을 줄이지 마.
>
> **3. 학습 (한 번에 하나, seed 2 → seed 3):**
> ```bash
> export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2   # 없으면: apt-get install -y libjemalloc2
> export MALLOC_CONF="oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1"
> python experiments/baby_products/run_experiments.py --shard H --seed 2 --dry-run   # repeat_add SASRec seed=2 정확히 1개
> nohup python -u experiments/baby_products/run_experiments.py --shard H --seed 2 --device cpu > runs/baby_products/queue-H-s2.log 2>&1 < /dev/null &
> ```
> seed 2가 `completed`로 끝난 뒤에만 `--seed 3`을 같은 방식으로 실행해. jemalloc은 SASRec의 큰 CE 로짓 할당 때문에 쓰는 것으로 epoch 시간이 약 40% 줄고 결과 수치는 바뀌지 않아. 쓴 사실은 환경 기록에 남겨.
>
> **4. 예상 시간과 재시작:** seed 1은 jemalloc으로 epoch당 약 15~18분, 약 13.5시간 걸렸어(epoch 24가 최적, 49에서 종료). 컨테이너가 13~18시간 간격으로 재시작되는 일이 있어. 끊기면 학습 도중 재개는 없으니 **끝나지 않은 seed는 처음부터** 다시 실행해(러너는 이미 `completed`인 run은 건너뛰어). 끊긴 시도의 epoch 기록과 로그는 지우지 말고 보존하고, 재시작 사실과 시각을 README에 적어. 같은 큐를 중복 기동하지 마.
>
> **5. 검증:** 각 seed의 첫 epoch train loss가 seed 1(3811.9718)과 달라야 해(편집·초기화가 다름). 같은 seed를 다시 돌리면 같은 값이 나오는지도 재시작 때 확인해. 참고로 seed 1의 결과는 최적 epoch 24, valid NDCG@20 0.0251, test Recall@20 0.0566, NDCG@20 0.0262야. `n_users_ranked`와 `n_users_with_truth`는 150,777이어야 해. **학습, 추천 생성, 평가가 모두 성공해야 `completed`**로 보고하고, 실패 로그와 구분해서 보고해.
>
> **6. 결과 정리·푸시:** `experiments/baby_products/results/session_H_extra_seeds/`에 `session_C_extra_seeds`와 같은 구성으로 올려줘: `README.md`(seed 1·2·3 지표 표, 평균±표본표준편차(n−1), 최적 epoch·조기 종료 epoch, 소요 시간, 재시작 이력), `metrics.csv`(seed 2·3), `summary_seeds.csv`, `manifests/`, `edited-train-sha256.json`, `training-status.json`, `weights.json`(`external_upload_status: not_uploaded`), `logs/`(`logs/`는 .gitignore에 걸리니 `git add -f`). 가중치·top-50·데이터는 Git에 올리지 마. README에는 다음 한계를 꼭 적어: (a) 편집 seed와 백본 seed가 함께 바뀌어 표준편차에 두 무작위성이 섞임, (b) repeat_add는 기존 이벤트를 같은 시각으로 복제하므로 SASRec에서 "직전 아이템 반복" 같은 쉬운 다음 아이템 예측 신호를 늘리고 BPR·LightGCN의 가중치 증가와 다르게 작동할 수 있음, (c) seed 3개는 유의성 검정이 아님. 푸시 전에 `git fetch`로 `youngmin` 최신 변경을 합치고(다른 세션의 변경을 되돌리지 마), **강제 푸시는 하지 마**. 완료되면 시작·종료 시각, 하드웨어, 실행 커밋(`git rev-parse HEAD`)과 함께 보고해줘.
