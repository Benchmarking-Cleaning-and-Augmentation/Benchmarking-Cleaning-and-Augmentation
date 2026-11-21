# 작업 L 추가 seed · Baby Products baseline × SASRec (seed 1, 2, 3)

seed 1은 기존 `session_L/`의 결과이고, seed 2·3은 이 폴더의 [extension_L_seed2/](extension_L_seed2/), [extension_L_seed3/](extension_L_seed3/)에 있습니다. 세 run 모두 학습, 최적 체크포인트 복원, 사용자 150,777명 top-50 추천 생성, K=10/20/50 평가까지 성공했습니다(`completed`, exit 0). 데이터, 설정(최대 300 epoch, eval_step 5, stopping_step 4, valid NDCG@20 선택)과 코드는 같고 seed만 바뀌었습니다. baseline은 편집이 없어 세 seed의 입력 train 해시가 같습니다(`c244b553…`).

## 테스트 지표 @20

| seed | 최적 epoch | 학습 epoch 수 | valid NDCG@20 | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 35 | 0.0272 | 0.05958 | 0.02616 | 825.1 | 0.0352 | 0.9844 | 0.2924 | 0.00534 |
| 2 | 34 | 60 | 0.0269 | 0.06085 | 0.02749 | 739.0 | 0.0756 | 0.9455 | 0.7740 | 0.00939 |
| 3 | 54 | 80 | 0.0270 | 0.06108 | 0.02771 | 713.6 | 0.0868 | 0.9348 | 0.8313 | 0.00955 |
| 평균 | | | | 0.06050 | 0.02712 | 759.2 | 0.0659 | 0.9549 | 0.6325 | 0.00810 |
| 표본 표준편차(ddof=1) | | | | 0.00080 | 0.00084 | 58.4 | 0.0272 | 0.0261 | 0.2960 | 0.00239 |

- n=3이므로 평균과 표준편차는 기술용이고 유의성은 주장하지 않습니다.
- 검증 NDCG@20(0.0269~0.0272)은 세 seed가 거의 같은데, 최적 epoch는 9, 34, 54로 크게 다릅니다. 테스트 Recall·NDCG는 seed 1이 조금 낮고, Coverage·APLT·Gini·Tail recall은 seed 1이 나머지와 크게 다릅니다(Coverage 0.29 대 0.77, 0.83). seed 1이 이른 epoch에서 멈춘 것과 관련이 있을 수 있지만 이 실험만으로 원인을 가를 수는 없습니다.
- seed가 바뀌면 모델 초기화와 negative sampling이 바뀝니다(baseline은 편집이 없어 입력 데이터는 같습니다).

## 실행 조건

- 명령: `python experiments/baby_products/run_experiments.py --shard L --seed {2,3} --device cpu` (seed 2 → seed 3 순서, 한 번에 하나).
- 하드웨어: Intel Xeon 2.3GHz 4코어(CPU 전용), RAM 15GiB, GPU 없음. 할당기는 jemalloc(`LD_PRELOAD=libjemalloc.so.2`, `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`), 스레드 4개.
- 환경: Python 3.12.3, PyTorch 2.15.0+cpu, RecBole 1.2.1. 학습 코드는 `method/coserec` 커밋 `9cf11dda`, 실행 시점 저장소 커밋은 `15fa7f42`입니다.
- 소요: seed 2는 약 13.1시간. seed 3은 컨테이너 재시작으로 네 번 중단된 뒤 다섯 번째 시도가 약 18.3시간 만에 끝났습니다. 중단된 시도는 [extension_L_seed3/INTERRUPTED.md](extension_L_seed3/INTERRUPTED.md)에 기록했고 결과에 쓰지 않았습니다.
- 가중치는 업로드하지 않았습니다(`not_uploaded`). 체크포인트와 top-50 CSV는 커밋하지 않았습니다.
