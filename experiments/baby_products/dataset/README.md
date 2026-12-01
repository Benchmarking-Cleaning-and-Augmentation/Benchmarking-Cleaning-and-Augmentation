# Baby Products 실험 데이터 (가공본)

Baby Products 54개 run(`../results_by_combo/`)이 모두 이 데이터로 학습·평가했습니다. 압축을 풀면 실험 때 기록한 SHA-256과 같은 파일이 됩니다.

| 파일 | 내용 | 행 수 |
|---|---|---:|
| `train.csv.xz` | 원본(편집 전) 학습 데이터. `user_id,item_id,rating,timestamp` | 939,529 |
| `valid.csv.xz` | 검증. 사용자당 1건 | 150,777 |
| `test.csv.xz` | 테스트. 사용자당 1건 | 150,777 |
| `item_stats.csv.xz` | 상품별 학습 빈도, 인기 순위, head/tail 구분(`item_id,train_count,pop_rank,group`) | 36,013 |
| `meta.json` | 통계와 분할 정보 | |

- 사용자 150,777명, 상품 36,013개. head는 학습 빈도 상위 20%(7,203개), 나머지 28,810개가 tail입니다.
- 출처: Amazon Reviews 2023 `Baby_Products`의 공식 5-core leave-last-out 분할(`last_out_w_his`)
  `https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/5core/last_out_w_his/Baby_Products.{train,valid,test}.csv.gz`
- 만든 방법: `python experiments/baby_products/prepare.py` (원본을 내려받아 `data/amazon_baby_products/`에 같은 파일을 만듭니다).
- 추천 지표를 계산할 때 "이미 본 아이템"을 빼는 기준은 이 `train.csv`(편집 전 원본)입니다. 편집된 학습 데이터(삭제·증강본)는 run마다 달라 여기에 넣지 않았습니다.

## 복원과 확인
```bash
cd experiments/baby_products/dataset
xz -dk *.csv.xz                      # train.csv, valid.csv, test.csv, item_stats.csv
sha256sum -c SHA256SUMS.original     # 실험 때 기록한 해시와 일치해야 함
```
