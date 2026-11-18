# KuaiRand-Pure · 세션 G 최종 결과 (uniform_prune × SASRec, seed 1)

담당 run 1개의 학습, 최적 체크포인트 복원, 점수 export, 세 평가 소스(standard_valid / standard_test / random_test) 평가가 모두 성공했습니다(`state: completed`, exit 0, 학습 55 epoch). 잠긴 pure-v1 코드·입력·config를 그대로 썼고, 실패한 실행은 `completed`로 세지 않았습니다.

- 실행 큐: `run_experiments.py --shard G --device cpu` (한 머신 한 큐)
- lock: `ready=true`, 실행 코드 `86fe0d8`, code_signature `830b9649…`, inputs_signature `b7b1778d…`, lock SHA-256 `4e48c342…`
- 편집 train 해시: `bafb4e0c22082ba272fe1367a9ec42b2fabc51333c4a99a23dbd90fef69edc9a` (uniform_prune, 이 머신에서 `prepare.py`·`apply_methods.py`를 다시 돌려 lock의 해시와 일치함을 확인)
- 하드웨어: CPU 4코어, RAM 15GB, GPU 없음. Python 3.12.3, torch 2.15.0+cpu, recbole 1.2.1, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1
- 할당기: jemalloc(`environment.json`의 `allocator_env`). session L이 SASRec에서 결과가 glibc와 같고 epoch가 약 17% 빨라짐을 확인한 설정입니다.
- 최종 실행 소요: 약 6.6시간(23,714초), 최대 RSS 약 3.5GB

## 모델 선택

| 최적 epoch | 최적 valid GAUC | 학습한 epoch | 종료 |
|---:|---:|---:|---|
| 30 | 0.590576 | 55 | 비개선 5회 연속(epoch 35~55) |

| 검증 epoch | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 55 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| valid GAUC | 0.5845 | 0.5871 | 0.5888 | 0.5895 | 0.5895 | **0.5906** | 0.5903 | 0.5894 | 0.5900 | 0.5903 | 0.5903 |

pure-v1은 최고점을 엄격하게 넘을 때만 개선으로 칩니다. 전체 값은 [epochs.csv](uniform_prune-SASRec-s1.epochs.csv)에 있습니다.

## 주 지표: 노출 이벤트 반응 예측 (is_click)

| 평가 소스 | pooled AUC | GAUC (사용자 가중) | macro AUC | 평가 이벤트 | 사용자 | AUC 사용자 |
|---|---:|---:|---:|---:|---:|---:|
| standard_valid | 0.6065 | 0.5906 | 0.5892 | 81,957 | 17,859 | 9,743 |
| standard_test | 0.5991 | 0.5810 | 0.5817 | 270,957 | 22,878 | 18,940 |
| random_test | 0.5981 | 0.6282 | 0.6291 | 1,001,763 | 23,655 | 19,800 |

- 모든 지표(보조 지표 포함)는 [metrics.csv](uniform_prune-SASRec-s1.metrics.csv), [metrics.json](uniform_prune-SASRec-s1.metrics.json)에 있습니다. 여기에는 tab별 AUC, 노출 후보 순위(Recall/NDCG@K), 두 로그의 공통 사용자 평가, 전체 어휘 top-50 인기 집중도(ARP/APLT/Gini/Coverage@10/20/50)가 들어 있습니다.
- 전체 어휘 top-50: Coverage@10 0.402, @20 0.487, @50 0.623, Gini@50 0.905, ARP@50 733.5.
- 이 점수는 보정된 CTR이 아닌 raw score에 대한 AUC입니다. standard_test와 random_test는 사용자·양성률·tab·아이템 분포가 달라, 두 값의 차이만으로 인과 효과나 정책 차이를 주장하지 않습니다. seed 1 단일 결과라 통계적 유의성도 주장하지 않습니다.

## 세션 G 담당 검증: 빈 이력 사용자와 평가 분모

uniform_prune는 학습 양성 24,446건을 균등 삭제했고(이벤트 488,927 → 464,481), 그 결과 **사용자 2명(user_id 20866, 23376)의 학습 이력이 완전히 사라졌습니다.** 활성 아이템도 7,083 → 7,057개로 줄었습니다(어휘는 7,083개로 고정).

- **평가 분모 유지:** 세 평가 소스의 이벤트, 양성·음성 수, 사용자 수, AUC 사용자·이벤트 수, 제외 사용자·이벤트 수가 baseline BPR(세션 A) 결과와 **모두 같습니다.** pruning으로 빈 이력이 생긴 사용자를 조건별로 빼지 않았습니다.
- **공통 fallback:** 이 2명의 평가 이벤트(standard_valid 3건, standard_test 11건, random_test 62건)는 모두 점수 0으로 처리됐고 순위 동점은 item_id 오름차순입니다. 이 사용자들은 평가에서 빠지지 않았습니다.
- `empty_history_users: 2`가 manifest와 lock의 편집 요약(`edit_summary`)에 모두 기록돼 있습니다.

## 실행 이력 (세 번의 시도)

컨테이너가 두 번 재부팅되어 학습이 중간에 끊겼습니다. 큐에는 중간 재개가 없어서 매번 epoch 1부터 다시 시작했습니다. 세 시도 모두 같은 코드·입력·설정이며, 세 시도에서 epoch 5, 10 검증과 loss가 소수점 열여섯 자리까지 같아 학습이 결정적으로 재현됐습니다.

| 시도 | 시작 (UTC) | 결과 |
|---|---|---|
| 1 | 11-16 04:12 | epoch 13까지 진행, 컨테이너 재부팅으로 중단 |
| 2 | 11-16 10:16 | epoch 34까지 진행(최고 epoch 30), 컨테이너 재부팅으로 중단 |
| 3 | 11-18 05:27 | 완료 |

시도 2의 epoch 기록과 로그는 `*.attempt2-vm-restarted.*` 파일로 남겼습니다. 최종 run의 `uniform_prune-SASRec-s1.log.txt`는 0바이트로 남았습니다(원인은 확인하지 않았습니다). epoch별 기록은 [epochs.csv](uniform_prune-SASRec-s1.epochs.csv)와 manifest에 있습니다.

## 파일

[status.json](status.json) · [environment.json](environment.json) · [manifest](uniform_prune-SASRec-s1.manifest.json) · [resolved_config](uniform_prune-SASRec-s1.resolved_config.json) · [metrics.csv](uniform_prune-SASRec-s1.metrics.csv) · [metrics.json](uniform_prune-SASRec-s1.metrics.json) · [epochs.csv](uniform_prune-SASRec-s1.epochs.csv) · [weights.json](weights.json)

## 가중치 보관 상태: `not_uploaded`

체크포인트 `best.pth`(2.2MB, SHA-256 `42b1dbcf4ec874bc298de773c2cf9f1563b268fd5774eb0342587ea5f04a74bd`)와 점수 CSV(random_test 15MB, standard_test 4MB, standard_valid 1MB, top50 5MB)는 이 컨테이너의 `runs/kuairand_pure/pure-v1/runs/uniform_prune-SASRec-s1/` 안에만 있고 외부에 올리지 않았습니다. 이 컨테이너는 재부팅·회수될 수 있어서, 보관하려면 그 전에 옮겨야 합니다. 경로는 공유 링크가 아닙니다.
