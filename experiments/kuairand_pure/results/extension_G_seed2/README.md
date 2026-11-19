# KuaiRand-Pure · 세션 G 확장 (uniform_prune × SASRec, 학습 seed 2·3)

잠긴 pure-v1의 18개 run이 **아닙니다.** 잠긴 seed 1 결과는 [session_G](../session_G/README.md)에 있고, 이 폴더들의 결과는 `audit_results.py`의 18개 감사에 들어가지 않습니다. seed 2는 이 폴더(`extension_G_seed2/`), seed 3은 [extension_G_seed3/](../extension_G_seed3/)에 있습니다(다른 세션의 `extension_<세션>_seed<N>` 명명 관례를 따름). 같은 잠긴 코드·입력·config를 쓰고 **학습 seed만** 바꿨습니다(`extension_G/run_seed.py`, lock `verify()` 통과 후 `train.execute()`를 그대로 호출하고 resolved_config·manifest·metrics의 seed 라벨만 바꿈).

**편집 train은 seed 1 것으로 고정**했습니다(해시 `bafb4e0c22082ba272fe1367a9ec42b2fabc51333c4a99a23dbd90fef69edc9a`). 그래서 seed 간 차이는 학습 무작위성(모델 초기화, 음성 샘플링)만 반영하고, uniform_prune가 어떤 이벤트를 지웠는지의 차이는 포함하지 않습니다. 세션 H·L의 Pure 확장과 같은 방식입니다. (같은 세션의 Baby 확장은 공용 러너의 `--seed`로 **편집 추출도 seed마다 새로** 하므로 방식이 다릅니다. Baby 결과와 비교할 때 이 점을 구분하세요.)

## 결과 (3 seed)

| seed | 최적 epoch | 학습 epoch | valid GAUC | standard_test GAUC | random_test GAUC | 학습 시간 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 (잠긴 run) | 30 | 55 | 0.5906 | 0.5810 | 0.6282 | 약 6.6h |
| 2 | 65 | 90 | 0.5910 | 0.5825 | 0.6280 | 약 10.8h |
| 3 | 70 | 95 | 0.5919 | 0.5820 | 0.6270 | 약 11.9h |
| **평균 ± 표본 SD (ddof=1)** | | | 0.5912 ± 0.0007 | 0.5818 ± 0.0008 | 0.6277 ± 0.0007 | |

| 지표 | standard_valid | standard_test | random_test |
|---|---:|---:|---:|
| pooled AUC 평균 ± SD | 0.6097 ± 0.0043 | 0.6019 ± 0.0036 | 0.6006 ± 0.0027 |
| GAUC 평균 ± SD | 0.5912 ± 0.0007 | 0.5818 ± 0.0008 | 0.6277 ± 0.0007 |
| macro AUC 평균 ± SD | 0.5899 ± 0.0007 | 0.5827 ± 0.0009 | 0.6285 ± 0.0008 |

- 세 seed 모두 세 평가 소스의 이벤트·양성·음성·사용자·AUC 사용자·AUC 이벤트 수가 **완전히 같습니다.** 빈 이력 사용자 2명(user_id 20866, 23376)도 매번 점수 0으로 포함됩니다.
- GAUC의 seed 간 표준편차는 0.0007~0.0008로 작아서, **학습 무작위성만으로는 결과가 거의 흔들리지 않았습니다.** 반면 최적 epoch는 30, 65, 70으로 크게 달랐고(valid GAUC가 오르내리며 늦게 최고점이 갱신됨), 그만큼 학습 시간이 6.6~11.9시간으로 달라졌습니다.
- 표준편차는 n=3 표본으로 구한 값이라 안정적이지 않습니다. 세 번만으로 통계적 유의성을 주장하지 않습니다.
- 모든 지표(노출 후보 순위, 전체 어휘 top-50 인기 집중도 포함)는 seed별 `metrics.csv`·`metrics.json`에 있습니다.

## 파일

`uniform_prune-SASRec-s<N>.{manifest.json,metrics.csv,metrics.json,epochs.csv,resolved_config.json,log.txt}`, `environment.json`. seed 3은 컨테이너 재부팅으로 한 번 끊겨 처음부터 다시 돌렸고, 끊긴 시도의 epoch 기록이 `uniform_prune-SASRec-s3.attempt1-container-restarted.epochs.csv`로 남아 있습니다(재시작 후 epoch 5·10·15 검증값은 이전 시도와 소수점 열여섯 자리까지 같았음). 가중치와 점수 CSV는 컨테이너의 `runs/kuairand_pure/pure-v1/extension/` 안에만 있고 `not_uploaded`입니다.
