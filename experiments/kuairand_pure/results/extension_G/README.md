# KuaiRand-Pure · 세션 G 확장 (uniform_prune × SASRec, 학습 seed 2·3)

잠긴 pure-v1의 18개 run이 **아닙니다.** 잠긴 seed 1 결과는 [session_G](../session_G/README.md)에 있고, 이 폴더의 결과는 `audit_results.py`의 18개 감사에 들어가지 않습니다. 같은 잠긴 코드·입력·config를 쓰고 **학습 seed만** 바꿨습니다(`extension_G/run_seed.py`, lock `verify()` 통과 후 `train.execute()`를 그대로 호출하고 resolved_config·manifest·metrics의 seed 라벨만 바꿈).

**편집 train은 seed 1 것으로 고정**했습니다(해시 `bafb4e0c22082ba272fe1367a9ec42b2fabc51333c4a99a23dbd90fef69edc9a`). 그래서 seed 간 차이는 학습 무작위성(모델 초기화, 음성 샘플링)만 반영하고, uniform_prune가 어떤 이벤트를 지웠는지의 차이는 포함하지 않습니다. 세션 H·L의 확장과 같은 방식입니다.

## 결과

| seed | 최적 epoch | valid GAUC | 학습 epoch | standard_test GAUC | random_test GAUC | 상태 |
|---:|---:|---:|---:|---:|---:|---|
| 1 (잠긴 run) | 30 | 0.5906 | 55 | 0.5810 | 0.6282 | completed |
| 2 | 65 | 0.5910 | 90 | 0.5825 | 0.6280 | completed |
| 3 | | | | | | 진행 중 |

seed 2의 pooled AUC는 standard_valid 0.6079, standard_test 0.6006, random_test 0.6004이고 macro AUC는 각각 0.5899, 0.5836, 0.6289입니다. 세 평가 소스의 이벤트·사용자·AUC 지원 수는 seed 1과 모두 같습니다(빈 이력 사용자 2명도 똑같이 점수 0으로 포함). seed 2는 최적 epoch가 65로 seed 1(30)보다 훨씬 늦었고, 그만큼 학습이 길었습니다(약 10.8시간). valid GAUC가 오르내림을 반복해서 종료가 늦어졌습니다.

세 seed만으로 통계적 유의성을 주장하지 않으며, seed 간 차이(약 0.0005~0.0015)는 작은 변동 폭으로 보는 것이 맞습니다.

## 파일

`uniform_prune-SASRec-s<N>.{manifest.json,metrics.csv,metrics.json,epochs.csv,resolved_config.json,log.txt}`, [environment.json](environment.json). 가중치와 점수 CSV는 컨테이너의 `runs/kuairand_pure/pure-v1/extension/` 안에만 있고 `not_uploaded`입니다.
