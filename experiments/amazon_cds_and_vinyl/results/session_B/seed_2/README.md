# CDS & Vinyl · session B · random_drop · seed 2

완료: BPR·LightGCN 학습, 최적 모델 복원, Top-50 내보내기와 최종 테스트 K=10·20·50 평가 모두 성공. 진행/실패 조건 없음. 이 폴더는 **seed 2만** 포함하며 metrics.csv 숫자 문자열은 원래 정밀도를 유지한다.

## 테스트 @20

| 백본 | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 0.05579773321708806 | 0.024963529521452033 | 95.66462389809163 | 0.15976985049565695 | 0.8654439601415116 | 0.7335011748909029 | 0.014027296360485268 |
| LightGCN | 0.06888339952856082 | 0.031159680263245743 | 95.80885966611774 | 0.12045109625754787 | 0.8744637946392253 | 0.6783596285106859 | 0.019082177931831312 |

## 최적 모델과 시간

| 백본 | 최적 epoch (0부터) | 검증 NDCG@20 | 마지막 시도 소요 초 (학습·출력·평가) | 시도 |
|---|---:|---:|---:|---:|
| BPR | 139 | 0.0338 | 10679.771 | 1 |
| LightGCN | 264 | 0.0427 | 205941.915 | 2 |

시간은 마지막 시도의 시작/종료 기준이며 중단 대기시간이나 이전 시도의 소요 시간과 구분한다. 실제 로그·중단 이력은 logs/ 및 training-status.json에 보존했다.

## 조건·데이터·출처

CPU, seed 2, 최대 총300 epochs, eval_step5, stopping_step4, 검증 NDCG@20 최적 모델 선택, Top-50, 최종 ks10/20/50. train_batch2048, eval_batch4096, export_batch512, embedding64, learning_rate0.001, LightGCN n_layers2. 원본 train1305012행, valid/test 각123876행. 윤지 고정 src/intervene.py random_drop budget_frac0.05로 요청/적용65251건 삭제, 편집train1239761행. 동일 seed의 편집 파일을 두 백본에서 공유했다. 원본 평가 분할·인기도 파일은 변경하지 않았다.

공통 학습·평가는 첨부 CoSeRec src/run_backbone.py, src/evaluate.py, config/bpr.yaml 및 config/lightgcn.yaml을 사용한다. sources.json의 CoSeRec 선언 커밋은 9cf11dda8828b9aabf1a92ebcd8284789b05da2e, Yunji 선언 커밋은 2749d9c41892b3c949f1f69b6b93e79577bf6ec0이다. 코드 ZIP에는 Git 이력이 없어 선언 커밋과 실제 실행 파일 SHA-256을 구분해 기록한다.

처음부터 모델·optimizer·조기종료·RNG·loader 상태를 복구용 체크포인트에 저장한다.

## 가중치·Top-50 Release

**게시 상태: Release 첨부파일 업로드 및 SHA-256 검증 완료.**

[Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-vinyl-session-b-seed2-20261123)

- [SHA256SUMS.txt](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-session-b-seed2-20261123/SHA256SUMS.txt)
- [random_drop-BPR-seed2-best-epoch139.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-session-b-seed2-20261123/random_drop-BPR-seed2-best-epoch139.pth)
- [random_drop-BPR-seed2-topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-session-b-seed2-20261123/random_drop-BPR-seed2-topk.csv.gz)
- [random_drop-LightGCN-seed2-best-epoch264.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-session-b-seed2-20261123/random_drop-LightGCN-seed2-best-epoch264.pth)
- [random_drop-LightGCN-seed2-topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-vinyl-session-b-seed2-20261123/random_drop-LightGCN-seed2-topk.csv.gz)

weights.json의 required 키 backbone/checkpoint/bytes/sha256/local_path를 유지하고 실제 Release 링크를 download_url에 기록한다. 복구용 latest.pth와 Top-50에 실제 사용한 최적 pth를 구분하며 후자만 Release에 첨부한다. checkpoint 내부 seed/epoch, manifest, 원래 CSV, 복원·출력 로그와 가중치 SHA-256을 대조한 증거는 provenance/seed-verification.json에 있다. 각 topk.csv.gz는 원본 topk.csv와 압축 해제 SHA-256이 일치하며 123876명×50개의 추천을 담는다.

## 보관 파일

README, metrics.csv, manifests/, logs/, training-status.json, data-meta.json, data-sha256.json, edited-train-sha256.json, weights.json을 보존했다. 실제 대용량 pth와 topk 압축본은 Git 트리에 넣지 않고 Release로 분리한다. 필수 seed 2 결과 파일 누락 없음.
