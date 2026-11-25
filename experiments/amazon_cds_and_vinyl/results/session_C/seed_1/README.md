# Amazon CDs & Vinyl — session_C

갱신: 2026-11-19T08:07:34.686066+09:00 (Asia/Seoul). 담당 C: random_add × BPR, LightGCN.

## 현재 상태와 최종 테스트 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | completed | 0.050752365268494304 | 0.022379207823478818 | 88.34085012431785 | 0.1923883560980335 | 0.012276140958983247 | 0.825046782670444 | 0.8243929730334564 |
| LightGCN | completed | 0.06432238690303206 | 0.028981484715065654 | 98.18071539281217 | 0.125642174432497 | 0.015706239168110918 | 0.8713848614376143 | 0.7016560367013539 |

## 최적 모델과 소요 시간

| 백본 | 최적 epoch (0 기준) | valid NDCG@20 | 해당 실행 구간 시간 |
|---|---:|---:|---|
| BPR | 164 | 0.0303 | 3시간 29분 23초 |
| LightGCN | 209 | 0.0391 | 38시간 44분 0초 |

## 재개 기록

사용자의 이어서 재개 지시에 따라 LightGCN 시도 2의 epoch 44 체크포인트에서 epoch 45부터 시도 3을 재개했습니다.
모델·옵티마이저·조기 종료 상태를 복원했습니다. 이전 로그에만 있던 epoch 45는 저장본이 없어 다시 계산합니다.
원본 프로토콜 큐는 미완료 작업을 처음부터 시작하지만 이번 명시적 재개 지시를 우선했습니다.
기존 체크포인트에는 난수 진행 상태가 없어 seed 1 초기화로 이어갔으며, 중단 없는 실행과 동일한 샘플링 경로를 보장할 수 없습니다.
이후 복구용 latest.pth는 모델·옵티마이저·조기 종료 상태 및 Python/NumPy/Torch RNG와 train/valid loader generator 상태를 저장합니다.
latest.pth는 복구용이며, Top-50은 검증 최적 best-resumed.pth에서 생성됩니다. 검증 경계는 검증/모델 선택 완료 후에 저장합니다.
원본 공통 run_backbone.py·evaluate.py·YAML은 변경하지 않고 별도 래퍼로 상태 복원/원자적 저장/heartbeat만 추가했습니다.
이전 중단 시도 1/2의 epoch·시간·가중치 위치·실험 조건은 provenance/README-before-resume.md에 보존했습니다.
시도 1/2의 소요 시간은 각각 약 8시간 19분, 9시간 22분(마지막 로그까지)이며 위 표의 재개 구간과 구분합니다.

## 고정 실험 조건

원본 train 1,305,012행, valid/test 각 123,876행. random_add 요청/적용 65,251건, 편집 후 1,370,263행.
편집 train SHA-256: baeb6aaeff8e85cc6e3a4258e1bae7746a8dce5330c4185566a2260ee9d52b9c.
윤지 원본 편집 파일을 두 백본이 공유하고 원본 평가 분할·인기도 통계를 그대로 사용합니다.
CPU·seed1·총 최대300epochs·eval_step5·stopping_step4·valid NDCG@20·Top50·최종 K10/20/50 유지.
train/eval/export batch 2048/4096/512. 데이터·배치·검증 설정을 축소하지 않았습니다.

## 산출물과 누락

metrics.csv는 완료된 백본만 K10/20/50 전체 지표를 원본 문자열 정밀도로 포함합니다.
weights.json은 backbone/checkpoint/bytes/sha256/local_path의 JSON 배열이며 실제 최적 복원 로그와 manifest를 확인한 가중치만 포함합니다.
실제 .pth와 Top50 CSV/gzip은 /workspace/downloads/session_C/에 별도 보존하고 DOWNLOADS.md에 링크합니다. 25MiB 분할본 복원은 RESTORE.md를 따릅니다.
원본 데이터 메타·입력 및 편집 train 해시·실제 manifests/logs·현재 상태는 이 폴더에 보존됩니다.
이전의 verification.json은 최초 BPR 패키지 검증 시점의 기록이며 최신 수집 검증은 resumed-verification.json입니다.
Git checkout이 없어 youngmin 브랜치 커밋/push는 하지 않았으며 요청한 경로의 로컬 결과 ZIP을 제공합니다.
미생성 최종 산출물: 없음. 두 백본 모두 완료.

체크포인트/최적 epoch 확인:

[
  {
    "backbone": "BPR",
    "best_epoch_zero_based": 164,
    "best_valid_ndcg20": 0.0303,
    "checkpoint": "/workspace/cds_random_add_C/runs/random_add-5pct-BPR-s1/recbole_ckpt/BPR-Nov-16-2026_05-57-37.pth"
  },
  {
    "backbone": "LightGCN",
    "best_epoch_zero_based": 209,
    "best_valid_ndcg20": 0.0391,
    "checkpoint": "/workspace/cds_random_add_C/runs/random_add-5pct-LightGCN-s1/resume_state/best-resumed.pth"
  }
]


## GitHub Release 보관

- [CDS_random_add_C_seed1_BPR_best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-1/CDS_random_add_C_seed1_BPR_best.pth) · SHA-256 `f7faefd1b9974e09cbeab3989be5d00dbbe227bc14c91745636e1a3a787db6a6`
- [CDS_random_add_C_seed1_BPR_topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-1/CDS_random_add_C_seed1_BPR_topk.csv.gz) · SHA-256 `88691d88ff70a569aa3ec9167062d0236fa34d65afa004348bd95d3c9fdb9c33`
- [CDS_random_add_C_seed1_LightGCN_best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-1/CDS_random_add_C_seed1_LightGCN_best.pth) · SHA-256 `bf7a9bd381db40e02052f9271d810b9d46f432ad949fbbab286425d60b4f51b6`
- [CDS_random_add_C_seed1_LightGCN_topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-random-add-session-C-seed-1/CDS_random_add_C_seed1_LightGCN_topk.csv.gz) · SHA-256 `5839ac907167900df1a810a4091a23530acfa45db478a7254b9af81504fbad0f`
