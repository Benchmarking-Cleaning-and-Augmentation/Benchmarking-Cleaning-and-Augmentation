# CDS & Vinyl · 담당 A · baseline · seed 2

갱신 2026-11-26T06:49:42+09:00. 상태: {"completed": 2}. 최종 테스트가 끝난 조건만 metrics.csv와 weights.json에 포함한다.

- **BPR: 완료.** 최적 epoch 184, 검증 NDCG@20 0.0356; 제어기 경과 시간 5시간 36분 44초 (중단 대기 포함 가능).
- **LightGCN: 완료.** 최적 epoch 259, 검증 NDCG@20 0.044; 제어기 경과 시간 59시간 50분 22초 (중단 대기 포함 가능).

## 최종 테스트 @20

| 백본 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Gini@20 | Coverage@20 | Tail Recall@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 0.05827602 | 0.02586338 | 90.45022644 | 0.17036633 | 0.84984362 | 0.76552534 | 0.01604925 |
| LightGCN | 0.07171688 | 0.03243849 | 96.74286383 | 0.11847977 | 0.87485742 | 0.67744209 | 0.02030979 |

표만 소수점 8자리로 표시한다. metrics.csv에는 완료된 백본의 K=10·20·50 전체 열과 원래 숫자 문자열을 보존한다. epoch는 RecBole과 같은 0부터 시작하는 번호다. 마지막 학습 시간이 아니라 검증 NDCG@20 최고 모델로 Top-50을 생성한다.

## 조건과 출처

- 원본 CDS & Vinyl train 1,305,012행; valid/test 각각 123,876행. 원본 분할·인기도 통계를 유지한다.
- baseline 요청/실제 편집 0/0건. 5% 비교 기준은 65,251건이다. 윤지 baseline 명령을 seed 2로 한 번 실행하고 두 백본이 같은 train을 공유한다.
- CPU, seed 2, 최대 300 epochs, eval_step 5, stopping_step 4, 검증 NDCG@20 선택, topk 50, 최종 ks 10 20 50.
- 학습 배치 2,048 / 평가 배치 4,096 / export_batch 512, CPU 스레드 4. 원본 config/bpr.yaml 및 config/lightgcn.yaml을 사용한다.
- CoSeRec 소스 커밋 주장: 9cf11dda8828b9aabf1a92ebcd8284789b05da2e. 소스 ZIP에는 Git 이력이 없어 커밋의 독립 검증은 불가능하다. 실행 파일 해시를 provenance/source_sha256.json에 보존한다.
- seed 1을 재사용하거나 재학습하지 않는다. seed 2·3은 새 초기화로 학습하며, 공통 run_backbone.py/evaluate.py 파일은 변경하지 않았다.
- 별도 래퍼는 원래 Trainer.fit을 실행하며 검증 직후 모델·옵티마이저·조기 종료·난수·샘플러 상태를 복구용 파일에 추가 저장한다. 재개 시 저장된 상태를 복원하며, 시도별 로그와 이력을 남긴다.

## 가중치·추천·해시와 다운로드

weights.json은 backbone/checkpoint/bytes/sha256/local_path 다섯 키를 가진 JSON 배열이다. 최종 추천 생성에 실제 복원한 최적 .pth만 등록한다. 복원 로그와 체크포인트 내부 epoch·점수 및 최종 manifest를 대조한다.

원본 .pth·topk.csv는 `/workspace/cds_baseline_A/additional_seeds/runs/` 아래에 보존한다. 별도 다운로드 .pth·topk.csv.gz·24 MiB 분할본은 `/workspace/experiments/amazon_cds_and_vinyl/results/session_A_downloads/seed_2`에 보존한다. [DOWNLOADS.md](DOWNLOADS.md)의 링크와 restore.py/downloads.json을 사용한다. 작은 결과 ZIP에는 실제 .pth·topk를 포함하지 않는다.

data-meta.json은 원본 meta.json을 바이트 그대로 복사한다. data-sha256.json은 원본 입력 해시, edited-train-sha256.json은 백본별 실제 학습 train의 해시다. 입력 파일 해시를 seed 1 사전 검사와 대조한다.

## 미완료·누락

- 요청 산출물 누락 없음. 두 백본 최종 테스트 완료.

학습·평가 로그는 logs/, 백본별 manifest는 manifests/, 실행 상태와 시도 이력은 training-status.json에 있다. 단순 PID나 체크포인트만으로 완료를 표시하지 않는다. 진행 상황과 완료 시 결과 ZIP은 실행 환경이 유지되는 동안 자동 갱신한다.

중단 알림 자동화 상태: {"enabled": false, "attempted_automation_id": "Automation_57f764ab18448191b362496500da4fb1", "reason": "too_many_active_automations", "current_count": 10, "plan_limit": 10, "recorded_at": "2026-11-20T17:51:22.339347+00:00", "training_affected": false, "packaging_watcher_running": true, "last_checked_at": "2026-11-21T16:14:07.400373+00:00", "last_interruption": {"run": "baseline-0-LightGCN-s2", "last_logged_epoch": 61, "recovery_epoch": 59, "resumed_at_epoch": 60, "rng_optimizer_sampler_restored": true, "attempt": 2, "cause": "unknown; no live processes at audit", "user_report_prepared": true}}. 계정의 활성 자동화 10개 한도로 알림 재활성화에 실패한 상태라면, 학습과 파일 자동 저장은 계속되지만 사용자 알림은 활성화되지 않은 것이다.


## GitHub Release

- [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/amazon-cds-and-vinyl-session-A-seed2)
- [session-A-seed2-BPR-best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/amazon-cds-and-vinyl-session-A-seed2/session-A-seed2-BPR-best.pth)
- [session-A-seed2-BPR-topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/amazon-cds-and-vinyl-session-A-seed2/session-A-seed2-BPR-topk.csv.gz)
- [session-A-seed2-LightGCN-best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/amazon-cds-and-vinyl-session-A-seed2/session-A-seed2-LightGCN-best.pth)
- [session-A-seed2-LightGCN-topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/amazon-cds-and-vinyl-session-A-seed2/session-A-seed2-LightGCN-topk.csv.gz)
