# Baby Products · 세션 G 확장 seed 3 (uniform_prune × SASRec) 및 3 seed 요약

원래 seed 1 결과([session_G](../session_G/README.md))를 대체하지 않는 추가 seed 실행입니다. seed 2는 [extension_G_seed2](../extension_G_seed2/README.md)에 있습니다. 두 seed 모두 공용 러너의 `--seed`로 **편집 추출과 모델 seed를 함께** 바꿨습니다(`apply_methods.py --seed N`, `run_experiments.py --shard G --seed N`). 데이터, 고정 코드(`method/coserec@9cf11dd` + 시퀀스 수정 `9a6af50`), config, 평가 설정, jemalloc 설정은 seed 1과 같습니다.

- 상태: `completed`(exit 0), 학습·top-50 추천 생성·평가 모두 성공, 150,777명 전원 평가
- 최종 실행: 11-20 09:34–18:49 UTC(약 9.3시간), CPU 4코어, GPU 없음
- 학습: 최적 epoch 14(valid NDCG@20 0.0258), 5회 연속 비개선으로 epoch 39에서 종료. 최적 체크포인트는 `SASRec-Nov-20-2026_09-36-14.pth`([weights.json](weights.json))
- 편집 train SHA-256 `9bfccce26c42b875…`. 학습 이력이 완전히 사라진 사용자는 **9명**(seed 1·2는 4명)이라 시퀀스 수정이 필요했고, 수정으로 모두 평가에 포함됩니다.

## 3 seed 결과 (test)

| 지표 | seed 1 | seed 2 | seed 3 | 평균 ± 표본 SD (ddof=1) |
|---|---:|---:|---:|---:|
| Recall@10 | 0.03766 | 0.03837 | 0.03826 | 0.03810 ± 0.00038 |
| NDCG@10 | 0.02064 | 0.02074 | 0.02117 | 0.02085 ± 0.00028 |
| Recall@20 | 0.05738 | 0.05871 | 0.05888 | 0.05832 ± 0.00082 |
| **NDCG@20** | 0.02559 | 0.02584 | 0.02634 | **0.02592 ± 0.00038** |
| Recall@50 | 0.09971 | 0.10069 | 0.09998 | 0.10013 ± 0.00051 |
| NDCG@50 | 0.03393 | 0.03411 | 0.03443 | 0.03416 ± 0.00026 |
| Coverage@20 | 0.3168 | 0.3005 | **0.5453** | 0.3875 ± 0.1368 |
| Gini@20 | 0.9825 | 0.9842 | 0.9680 | 0.9782 ± 0.0089 |
| ARP@20 | 807.9 | 822.4 | 802.7 | 811.0 ± 10.2 |
| Tail recall@20 | 0.00487 | 0.00525 | 0.00735 | 0.00582 ± 0.00133 |

| seed | 최적 epoch | 종료 epoch | valid NDCG@20 | 학습 시간 |
|---:|---:|---:|---:|---:|
| 1 | 9 | 34 | 0.0258 | 약 9h |
| 2 | 9 | 34 | 0.0260 | 약 8.6h |
| 3 | 14 | 39 | 0.0258 | 약 9.3h |

- 정확도 지표(Recall, NDCG)의 seed 간 변동은 작습니다(NDCG@20 표준편차 0.0004, 평균의 약 1.5%).
- **노출 다양성 지표는 seed 3에서 눈에 띄게 달랐습니다.** Coverage@20이 0.30~0.32에서 0.545로 뛰었고 Gini도 0.968로 낮아졌습니다. 최적 epoch가 14로 다른 두 seed(9)보다 늦은 것과 관련이 있을 수 있지만, 원인은 확인하지 않았습니다. n=3이라 평균과 표준편차(특히 Coverage의 SD 0.137)는 안정적이지 않고, 이 차이를 uniform_prune 효과로 해석하면 안 됩니다. 같은 지표의 seed 변동이 이만큼 클 수 있다는 점은 다른 기법과 비교할 때 고려해야 합니다.
- 세 번만으로 통계적 유의성을 주장하지 않습니다. 이 방식은 편집 추출도 seed마다 새로 하므로, 편집 train을 고정하고 학습 seed만 바꾼 Pure의 3 seed 요약([extension_G_seed2/README.md](../../../kuairand_pure/results/extension_G_seed2/README.md))과 변동의 의미가 다릅니다.

## 실행 이력

이 run은 컨테이너 재부팅으로 **세 번 중단된 뒤 네 번째 시도에서 완료**됐습니다. 매번 epoch 0부터 다시 시작했고(큐에 중간 재개가 없음), 네 번의 시도에서 epoch 0·1의 손실과 epoch 4·9·14의 검증 값이 모두 같게 재현됐습니다. 중단된 시도의 로그는 [interrupted-attempts/](interrupted-attempts/)에 있고 결과로 쓰지 않았습니다.

| 시도 | 시작 (UTC) | 중단 | 도달 |
|---|---|---|---|
| 1 | 11-19 21:20 | 11-20 01:05 | epoch 15 |
| 2 | 11-20 01:05 | 05:55 | epoch 20 |
| 3 | 11-20 05:56 | 09:34 | epoch 14 |
| 4 | 11-20 09:34 | 완료 18:49 | epoch 39 종료 |

## 가중치 보관 상태: `not_uploaded`

체크포인트는 `runs/baby_products/runs/uniform_prune-5pct-SASRec-s3/recbole_ckpt/`에 있습니다. 그 디렉터리에는 중단된 세 시도가 남긴 체크포인트 3개도 함께 있으니, 결과에 해당하는 것은 [weights.json](weights.json)에 적힌 `SASRec-Nov-20-2026_09-36-14.pth` 하나입니다. 외부에는 올리지 않았고, 컨테이너가 재부팅·회수되면 사라질 수 있습니다.
