# Session F 추가 seed · Baby Products coserec(insert-only) seed 2

`../session_F/`의 seed 1에 이어 같은 설정으로 seed 2를 더 돌린 결과입니다(seed 3은 다른 세션이 `../session_F_seed3_*/`에서 진행). 가중치와 top-50 CSV는 올리지 않았습니다.

## 테스트 지표 @20 (seed 1은 `../session_F/metrics.csv`)

| 백본 | seed | 최적 epoch | valid NDCG@20 | Recall | NDCG | ARP | Gini | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BPR | 2 | 14 | 0.0158 | 0.03234 | 0.01313 | 1282.9 | 0.9941 | 0.2901 |
| LightGCN | 2 | 49 | 0.0196 | 0.03430 | 0.01446 | 742.5 | 0.9782 | 0.4154 |

- 완료: coserec-5pct-BPR-s2, coserec-5pct-LightGCN-s2
- 미완료: 없음

## 해석상 주의

- seed를 바꾸면 coserec이 뽑는 삽입 샘플(편집)과 모델 초기화·negative sampling이 함께 바뀝니다. 변동의 원인을 하나로 가를 수 없고 seed 2만으로 유의성을 주장하지 않습니다.
- 편집은 insert-only(`--sub_frac 0`)이고 train은 986,505건입니다. 편집 manifest는 [manifests/](manifests/)에 있습니다.
- 이 머신의 컨테이너가 하루에 한 번쯤 재시작되어 진행 중이던 run이 중단되고 처음부터 다시 돌았습니다. 완료한 run의 결과만 위에 들어 있습니다.
- 전체 지표(반올림 없음)는 [metrics.csv](metrics.csv)에 있습니다.
