# CDS & Vinyl · session E · seed 2

완료 2/2. 상태 시각 2026-11-25T22:15:39.479978+00:00. seed 1 결과는 ../seed_1/에 보존한다.

| 백본 | 상태 | 최적 epoch (0-based) | 검증 NDCG@20 | 소요 시간(초) |
|---|---|---:|---:|---:|
| BPR | completed | 204 | 0.0342 | 24667.99921923998 |
| LightGCN | completed | 214 | 0.0432 | 173361.950322073 |

## 최종 테스트 @20

| backbone | recall@20 | ndcg@20 | arp@20 | aplt@20 | tail_recall@20 | gini@20 | coverage@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 0.05676644386321806 | 0.025432090676600332 | 90.17255279473022 | 0.1749931382995899 | 0.014911900635470826 | 0.8440681993305104 | 0.774935660736265 |
| LightGCN | 0.07012657819109432 | 0.031600919148372444 | 100.90314750234106 | 0.11395750589298977 | 0.018089254766031196 | 0.8846171988366094 | 0.6518406624146805 |

## 조건과 보존

uniform_prune × BPR·LightGCN, 편집과 학습 seed 2. seed별 편집은 원본 yeji 코드로 1회 생성해 두 백본이 공유한다. 원본 train 1,305,012행, 요청 65,251건, 실제 65251건 제거, 편집 후 1239761행. 원본 valid/test/item_stats/meta와 입력 해시는 seed 1과 동일하며 분할을 새로 만들지 않는다.

첨부 CoSeRec 고정 run_backbone.py/evaluate.py와 YAML을 공통 사용한다. CPU, 최대300 epochs, eval_step5, stopping_step4, 검증 NDCG@20 모델 선택, Top50, 최종 K10/20/50. 배치 train2048/eval4096, embedding64, lr0.001, LightGCN2 layers, CPU threads4. seed 이외 설정을 바꾸지 않는다. 각 run은 처음부터 시작하며 재개 어댑터를 적용하지 않는다. 실패 시 자동 재시작하지 않고 큐를 멈춘다.

metrics.csv는 완료된 테스트 CSV의 전체 지표 숫자 문자열을 원래 정밀도로 보관한다. 아직 미완료인 결과·가중치·Top50은 누락 상태이며 최종 결과로 집계하지 않는다. weights.json은 backbone/checkpoint/bytes/sha256/local_path 키의 배열이다. 실제 Top50에 사용한 최적 .pth를 로그·manifest·체크포인트와 대조한다. 별도 다운로드 위치는 downloads.json과 /workspace/downloads/session_E/seed_2이다. 원본 .pth/topk.csv는 runs에 유지한다. gzip -dk <backbone>-topk.csv.gz 로 복원한다. 현재 파일 크기 거부가 없어 분할하지 않았다.

실행 상태·명령행·heartbeat는 training-status.json, 실제 로그는 logs에 있다. 세부 코드 출처와 소스 해시는 provenance.json, 원본 프로토콜은 protocol에 보관했다. 이 결과는 yeji 브랜치의 session_E 아래에 보관하며, 세 seed 집계는 상위 폴더의 metrics_by_seed.csv와 metrics_summary.csv에 있다.
