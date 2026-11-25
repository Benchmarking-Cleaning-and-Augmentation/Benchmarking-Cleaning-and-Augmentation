# Amazon CDs & Vinyl — session_C

정리 시각: 2026-11-17T16:58:08.931313+09:00 (Asia/Seoul). 담당 C: `random_add × BPR, LightGCN`.
고유 실험 조건은 신규 2건·기존 결과 재사용 0건입니다. BPR 완료 1건, 진행 중 0건,
LightGCN 중단 1건이며, LightGCN은 두 차례 시도 모두 중단되었습니다. 이 폴더 정리는 기존 파일만 사용하며 학습을 재시작하지 않았습니다.

## 상태와 테스트 지표 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 완료 | 0.050752365268494304 | 0.022379207823478818 | 88.34085012431785 | 0.1923883560980335 | 0.012276140958983247 | 0.825046782670444 | 0.8243929730334564 |
| LightGCN | 중단 | — | — | — | — | — | — | — |

`metrics.csv`에는 완료된 BPR의 K=10·20·50 전체 지표 1행만 넣었습니다.
CSV의 모든 필드는 원본 테스트 CSV 문자열을 그대로 보존하며, 부동소수점 재변환이나 반올림을 하지 않았습니다.
평가 사용자는 123,876명, tail 테스트 지원 수는 55,392명입니다.

## 모델 선택과 시간

| 백본/시도 | 최적 checkpoint epoch (0 기준) | valid NDCG@20 | 마지막 학습 epoch (0 기준) | 소요 시간 |
|---|---:|---:|---:|---|
| BPR | 164 | 0.0303 | 189 | 3시간 29분 23초 (학습 시작~최종 테스트 평가 완료) |
| LightGCN 시도 1 | 39 (중간) | 0.0271 (중간) | 40 | 약 8시간 19분 42초 (마지막 학습 로그까지) |
| LightGCN 시도 2 | 44 (중간) | 0.0286 (중간) | 45 | 약 9시간 22분 43초 (마지막 학습 로그까지) |

epoch 164는 165번째 epoch입니다. BPR은 epoch 189 이후 조기 종료하고 epoch 164의 최적 가중치를 복원해 Top-50을 생성했습니다.
최적 체크포인트의 epoch·검증 점수, manifest, 실제 복원 로그가 일치하는지 확인했습니다.
LightGCN 중간 점수는 최종 테스트 결과가 아닙니다. 두 번째 시도는 epoch 45 학습/44 검증까지 기록한 뒤 프로세스가 사라졌습니다.
정확한 중단 시각·원인은 알 수 없고 종료 코드와 traceback도 없습니다.
기존 상태 파일에 남은 `training`은 실제 프로세스 부재를 확인해 `interrupted`로 정정했습니다.
시간은 원본 상태의 UTC 시각을 사용했고, 중단 시도는 UTC+08 호스트 로그(분 단위)를 기준으로 산정한 대략적인 하한입니다.

## 실험 조건

- 데이터: 제공된 CDS & Vinyl ZIP 그대로. train 1,305,012행, valid/test 각 123,876행, 상품 89,370개.
- 편집: 윤지 원본 `src/intervene.py --method random_add --budget_frac 0.05 --seed 1`.
- 요청 65,251건, 실제 추가 65,251건, 제거 0건, 편집 후 train 1,370,263행.
- 편집 파일은 한 번 생성해 BPR/LightGCN이 공유. 추가된 쌍의 중복/held-out 중첩 0건.
- 편집 train SHA-256: `baeb6aaeff8e85cc6e3a4258e1bae7746a8dce5330c4185566a2260ee9d52b9c`.
- 원본 valid/test/item_stats/meta와 train 해시가 최초 입력 기록과 일치함을 다시 확인했습니다.
- 공통 코드: 첨부 CoSeRec `src/run_backbone.py`, `src/evaluate.py`, 백본 YAML 원본 유지.
- CPU, seed 1, 최대 300 epochs, eval_step 5, stopping_step 4, valid NDCG@20 선택.
- train/eval/export batch 2048/4096/512, embedding 64, learning_rate 0.001; LightGCN n_layers 2.
- 전체 상품 검증, Top-50 생성, 최종 테스트 K=10·20·50. 배치·데이터·검증 설정을 줄이지 않았습니다.
- 출처 파일에 명시된 커밋: 윤지 `2749d9c41892b3c949f1f69b6b93e79577bf6ec0`, CoSeRec `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`.
  첨부 ZIP에는 Git 이력이 없어 커밋 정체성은 독립 검증할 수 없으며, 실제 소스 파일 해시를 provenance에 보관합니다.

## 가중치와 Top-50 보관

`weights.json`은 영민 형식에 맞춘 JSON 배열이며 각 항목은 정확히 `backbone`, `checkpoint`, `bytes`, `sha256`, `local_path` 키를 가집니다.
완료된 BPR 최적 `.pth`만 들어 있습니다. checkpoint 내부 epoch 164, valid NDCG@20 0.0303과 실제 복원 로그가 일치합니다.
원본 가중치 위치: `/workspace/cds_random_add_C/runs/random_add-5pct-BPR-s1/recbole_ckpt/BPR-Nov-16-2026_05-57-37.pth`.
별도 다운로드 원본 `.pth`: `/workspace/downloads/session_C/BPR-Nov-16-2026_05-57-37.pth`.
BPR Top-50 원본: `/workspace/downloads/session_C/BPR_topk.csv` (6,193,800행), gzip: `/workspace/downloads/session_C/BPR_topk.csv.gz`.
LightGCN 시도 1/2의 중간 `.pth`도 `INCOMPLETE_` 접두사로 별도 다운로드 보존합니다.
이들은 Top-50 생성에 사용되지 않았으므로 `weights.json`에 넣지 않았습니다.
전체 파일/분할 파일의 경로·bytes·SHA-256은 `downloads.json`, Top-50 정보는 `topk-files.json`에 있습니다.

결과 ZIP은 작은 보고서·manifest·로그·메타데이터만 포함합니다. 실제 `.pth`와 `topk.csv`는 ZIP 밖에 별도 보존됩니다.
큰 파일 다운로드 제한에 대비해 가중치와 gzip을 25 MiB 조각으로도 제공하며 `RESTORE.md`와 `restore.py`로 복원·검증할 수 있습니다.

## 파일 구조와 누락

- `metrics.csv`: 완료된 최종 테스트만, 원래 정밀도 그대로.
- `manifests/BPR.json`, `manifests/LightGCN.json`: 실제 원본 manifest. LightGCN은 학습 미완료로 편집 정보만 있습니다.
- `logs/`: BPR/LightGCN 실제 학습·평가 로그, 시도 1 중단 로그, 큐·편집·설치 로그.
- `training-status.json`: 완료/중단을 구분한 현재 상태와 원래 실행 명령.
- `data-meta.json`, `data-sha256.json`, `edited-train-sha256.json`: 원본 메타와 실제 입력/학습 train 해시.
- `provenance/`: 설정·입력·편집 검증, 체크포인트 확인, 최초 상태 사본, 코드 해시·환경 기록.
- 누락: LightGCN 최종 테스트 CSV, Top-50, 최종 학습 manifest, 최종 Top-50용 최적 가중치. 중단으로 아직 생성되지 않았습니다.
- 현재 작업공간에는 `youngmin` Git checkout과 원본 `experiments/baby_products/results/session_D/`가 없습니다.
  요청된 경로와 필드 구조로 로컬 폴더를 작성했으며 Git 브랜치 반영·커밋·push는 수행하지 않았습니다.
- 현재 진행 중인 학습이 없어 자동으로 끝날 작업은 없습니다. 후속 학습이 완료되면 새 manifest·실제 Top-50 체크포인트·최종 테스트를 확인해 추가 정리해야 합니다.
