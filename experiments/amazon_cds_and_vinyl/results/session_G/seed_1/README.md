# CDS & Vinyl · 담당 G · uniform_prune × SASRec · seed 1

## 실행 상태 및 최종 테스트 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Tail Recall@20 | Gini@20 | Coverage@20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SASRec | completed | 0.13155897833317187 | 0.06765127365883428 | 72.33759364202912 | 0.29671526365074746 | 0.060857163489312534 | 0.7485721636571583 | 0.9327738614747678 |

`metrics.csv`는 seed 1의 성공한 최종 테스트 CSV를 바이트 그대로 복사했으며 K=10·20·50 전체 지표와 원래 정밀도를 유지합니다. seed 2·3 결과는 이 폴더에 포함하지 않습니다.

## 모델 선택과 소요 시간

- 실제 Top50에 복원한 최적 epoch: **134 (0-based; 실제 135번째)**, 검증 NDCG@20 **0.0546**.
- 완료한 epoch: 160. 최대 300 이내에서 기존 조기 종료 규칙으로 종료.
- 누적 완료 학습 로그 시간: 124시간 15분 50.88초, 누적 검증 로그 시간: 42분 55.86초. 재계산된 epoch를 포함합니다.
- 최초 학습 시작부터 완료까지 경과: 138시간 14분 9.78초. 환경 중단 대기를 포함하며 실제 계산 시간과 다릅니다. 상세는 `timing.json`.
- 학습·Top50 생성·최종 평가 종료 코드 0. 모든 테스트 사용자 123,876명, Top50 총 6,193,800행의 사용자·순위·중복 항목 검증 완료.

## 고정 실험 조건

- 담당 G만 실행: uniform_prune × SASRec, 편집·학습 seed 1, CPU.
- 원본 train 1,305,012행, 예산 5%=65,251건, 요청/실제 삭제 65,251건, 편집 후 1,239,761행.
- yeji 첨부 uniform_prune.py 및 공통 CoSeRec run_backbone.py/evaluate.py/SASRec YAML 사용. 원본 train/valid/test/item_stats/meta와 편집 train SHA-256 재검증 완료.
- epochs 최대 300, eval_step=5, stopping_step=4, train_batch_size=2048, eval_batch_size=4096, history=50, 검증 NDCG@20 모델 선택, Top50, 최종 ks=10·20·50. 데이터·배치·검증 축소 없음.
- 최초 시도는 6명의 학습 기록 전체 삭제로 테스트 시퀀스 누락을 발견해 학습 전에 실패했습니다. 사용자 승인으로 sequences.py만 첨부 yeji 구현으로 교체했습니다. validation-only 사용자의 테스트 입력을 생성하며 validation 기록을 학습 예제로 추가하지 않았습니다.
- 환경 중단 후 첫 재개는 epoch 9→10이며 원본 RNG 상태가 없어 연속 실행과 난수 경로가 달라질 수 있습니다. 이 한계를 보존합니다. 두 번째 재개 epoch 19→20은 모델·옵티마이저·조기 종료 및 Python/NumPy/Torch/loader RNG를 복원했습니다. 상세는 logs/session_* 및 provenance/.
- 선언 소스 커밋: yeji 9a6af506111f0dec3421f71347b54ed6cbe58610, CoSeRec 9cf11dda8828b9aabf1a92ebcd8284789b05da2e. 첨부 ZIP에 Git 이력이 없어 선언 커밋 객체 자체는 직접 검증하지 못했으며 실제 실행 소스 해시는 보존합니다.

## Release 가중치·Top50

[seed 1 Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-uniform-prune-session-G-seed-1)

- [SASRec 실제 최적 .pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/untagged-460b3ce646ddd09364ab/SASRec-s1-best.pth) — 69,925,415 bytes
- [SASRec Top50 csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/untagged-460b3ce646ddd09364ab/SASRec-s1-topk.csv.gz) — 59,955,778 bytes

GitHub 자산의 실제 크기·SHA-256 digest가 로컬과 일치함을 확인했습니다. `weights.json`은 실제 Top50에 사용한 최적 모델만 담는 배열이며 checkpoint에 다운로드 URL, bytes·sha256·local_path를 기록합니다. 복구용 latest.pth는 포함하지 않습니다. Top50 압축 해제 후 SHA-256도 원본과 일치합니다.

```sh
gzip -dc SASRec-s1-topk.csv.gz > topk.csv
```

대용량 모델·추천 파일은 Git 커밋에 포함하지 않고 Release에 보관합니다. `downloads.json`과 Release의 `SHA256SUMS.json`에서 해시를 확인할 수 있습니다.

## 저장 파일 및 검증

README, metrics.csv, manifests/SASRec.json, logs/, training-status.json, data-meta.json, data-sha256.json, edited-train-sha256.json, weights.json, downloads.json, timing.json, checkpoint-verification.json, publication-verification.json, provenance/.

manifest의 seed/backbone_seed/run_name, 학습 명령, 최적 모델 복원 로그, 실제 .pth 내부 seed·epoch·검증값, 원본 최종 테스트 CSV를 대조했습니다. 필수 파일 누락은 없습니다. 이전 학습 전 실패와 재개 이력은 최종 성공 결과와 구분해 보존했습니다.

대상 경로는 `yeji` 브랜치 `experiments/amazon_cds_and_vinyl/results/session_G/seed_1/`입니다. 기존 저장소의 seed별 session 형식을 따릅니다. 원격 youngmin 트리에는 session_D 경로가 없어 해당 폴더와 직접 대조할 수 없었습니다. 업로드는 별도 작업 폴더에서 진행했고 seed 2·3 학습 코드·데이터·출력 경로는 유지했습니다.
