# CDS & Vinyl · session B · random_drop · seed 1

완료: BPR·LightGCN 학습, 최적 모델 복원, Top-50 내보내기와 최종 테스트 K=10·20·50 평가 모두 성공. 진행/실패 조건 없음. 이 폴더는 **seed 1만** 포함하며 metrics.csv 숫자 문자열은 원래 정밀도를 유지한다.

## 테스트 @20

| 백본 | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 0.056112564177080305 | 0.024990196576178042 | 88.19078796538474 | 0.17921429494010138 | 0.8376120875465842 | 0.7806087053821192 | 0.016049248989023684 |
| LightGCN | 0.06947269850495658 | 0.03143549544950693 | 98.33851109173689 | 0.11592762116955665 | 0.8797579031637153 | 0.6656036701353922 | 0.0178184575389948 |

## 최적 모델과 시간

| 백본 | 최적 epoch (0부터) | 검증 NDCG@20 | 마지막 시도 소요 초 (학습·출력·평가) | 시도 |
|---|---:|---:|---:|---:|
| BPR | 239 | 0.034 | 17199.565 | 1 |
| LightGCN | 239 | 0.0423 | 29331.559 | 5 |

시간은 마지막 시도의 시작/종료 기준이며 중단 대기시간이나 이전 시도의 소요 시간과 구분한다. 실제 로그·중단 이력은 logs/ 및 training-status.json에 보존했다.

## 조건·데이터·출처

CPU, seed 1, 최대 총300 epochs, eval_step5, stopping_step4, 검증 NDCG@20 최적 모델 선택, Top-50, 최종 ks10/20/50. train_batch2048, eval_batch4096, export_batch512, embedding64, learning_rate0.001, LightGCN n_layers2. 원본 train1305012행, valid/test 각123876행. 윤지 고정 src/intervene.py random_drop budget_frac0.05로 요청/적용65251건 삭제, 편집train1239761행. 동일 seed의 편집 파일을 두 백본에서 공유했다. 원본 평가 분할·인기도 파일은 변경하지 않았다.

공통 학습·평가는 첨부 CoSeRec src/run_backbone.py, src/evaluate.py, config/bpr.yaml 및 config/lightgcn.yaml을 사용한다. sources.json의 CoSeRec 선언 커밋은 9cf11dda8828b9aabf1a92ebcd8284789b05da2e, Yunji 선언 커밋은 2749d9c41892b3c949f1f69b6b93e79577bf6ec0이다. 코드 ZIP에는 Git 이력이 없어 선언 커밋과 실제 실행 파일 SHA-256을 구분해 기록한다.

seed1 LightGCN은 epoch49 체크포인트에 원래 RNG가 없어 최초 재개 경계에서 seed1을 재초기화했다. 이후 복구는 RNG·loader 상태를 함께 복원했다. 따라서 중단 없는 단일 실행과 비트 단위 동일성은 보장하지 않는다. 영민 기본 큐의 처음부터 재실행 대신 사용자의 명시적 요청에 따라 checkpoint에서 이어갔다.

## 가중치·Top-50 Release

**게시 상태: Release 첨부파일 업로드 및 SHA-256 검증 완료.**

[Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-vinyl-session-b-seed1-20261123)

- [SHA256SUMS.txt](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-session-b-seed1-20261123/SHA256SUMS.txt)
- [random_drop-BPR-seed1-best-epoch239.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-session-b-seed1-20261123/random_drop-BPR-seed1-best-epoch239.pth)
- [random_drop-BPR-seed1-topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-session-b-seed1-20261123/random_drop-BPR-seed1-topk.csv.gz)
- [random_drop-LightGCN-seed1-best-epoch239.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-session-b-seed1-20261123/random_drop-LightGCN-seed1-best-epoch239.pth)
- [random_drop-LightGCN-seed1-topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-session-b-seed1-20261123/random_drop-LightGCN-seed1-topk.csv.gz)

weights.json의 required 키 backbone/checkpoint/bytes/sha256/local_path를 유지하고 실제 Release 링크를 download_url에 기록한다. 복구용 latest.pth와 Top-50에 실제 사용한 최적 pth를 구분하며 후자만 Release에 첨부한다. checkpoint 내부 seed/epoch, manifest, 원래 CSV, 복원·출력 로그와 가중치 SHA-256을 대조한 증거는 provenance/seed-verification.json에 있다. 각 topk.csv.gz는 원본 topk.csv와 압축 해제 SHA-256이 일치하며 123876명×50개의 추천을 담는다.

## 보관 파일

README, metrics.csv, manifests/, logs/, training-status.json, data-meta.json, data-sha256.json, edited-train-sha256.json, weights.json을 보존했다. 실제 대용량 pth와 topk 압축본은 Git 트리에 넣지 않고 Release로 분리한다. 필수 seed 1 결과 파일 누락 없음.
