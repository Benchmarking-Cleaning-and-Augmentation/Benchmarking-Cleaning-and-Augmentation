# CDS & Vinyl · HSD · BPR · seed 3

학습·추천 생성·최종 평가 모두 완료. 이 채팅의 기존 결과와 최적 체크포인트를 사용했으며 재학습하지 않았다.

## 최종 테스트 @20

| 백본 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Gini@20 | Coverage@20 | Tail Recall@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 0.05432852 | 0.02426085 | 99.16630461 | 0.15761124 | 0.87376917 | 0.71786953 | 0.01409951 |

metrics.csv는 K=10·20·50 전체 지표의 **원본 평가 CSV 숫자 문자열**을 보존한다. 표만 8자리로 표시한다. seed 2·3은 기존 전달용 CSV의 pandas 재직렬화 대신 원래 evaluator CSV를 사용해 마지막 자리까지 보존했다. seed 열은 BPR 학습 seed이며 hsd_seed=1을 별도 명시했다. 원본 CSV는 provenance/metrics-original.csv에 그대로 보관했다.

## 최적 모델과 시간

- 실제 학습 116 epoch; 최적 epoch **104 (0부터 시작; 105번째 epoch)**; 검증 NDCG@20 **0.0328**.
- HSD 재사용·검사 10.758960754초; BPR 학습·매 epoch 검증·top-50 내보내기 14506.809328233초; 최종 평가 19.415128690초; 합계 **14536.983417677초**. 설치·이번 업로드 검증 시간 제외.
- 학습 로그 시간 합 4622.30초, 검증 로그 시간 합 9816.78초. 내보내기 단독 시간은 별도 계측되지 않아 미확인이다.
- seed 2·3은 CPU 스레드2씩 병렬 실행했다. 각 경과 시간은 공유 CPU 자원을 사용하는 동안의 시간이다.
- 최적 가중치 복원 로그·체크포인트 내부 seed/epoch/검증 점수·manifest·원본 최종 CSV를 대조했다. 기존 가중치로 전 사용자 top-50을 다시 생성해 **6,193,800행 전체가 원본과 완전 일치**했고, 원본 평가 코드로 지표를 재계산했다. provenance/checkpoint-verification.json 참조.

## 편집 데이터와 두 seed

- 원본 train **1,305,012행 → 1,239,761행**. 실제 삭제 **65,251건**, 실제 비율 **5.000030651059147348836639050%**; 요청 5%를 round(1,305,012×0.05)한 예산과 일치한다.
- HSD 정제 데이터 생성 seed **1**, BPR 학습 seed **3**. src/interventions/hsd.py --reuse_from으로 첨부 hsd_prepared_cds.zip을 별도 run에 재사용했다. 재사용 명령의 --seed는 HSD 출처와 일치하는 1이고, run_backbone.py --seed가 3다.
- BPR seeds 1·2·3이 **동일한 정제 train을 공유**한다. 편집 train SHA-256: `c75013c5858f2c9e9bba8d0259b4d20b734352a51442ed85dd1847e09cd0eb3f`.
- 원래 manifest.json의 seed=1은 HSD 정제 seed다. backbone_seed=3가 학습 seed다. manifest를 임의로 바꾸지 않고 원본 그대로 보존했다.
- **HSD 정제 모델 가중치는 미확인/미제공**: 첨부 ZIP에는 train_edited.csv와 manifest.json만 있다. weights.json의 .pth는 HSD 정제 후 학습한 **BPR 추천 백본 가중치**이며 HSD 모델 가중치가 아니다.

## 실제 학습 설정과 코드 출처

- 첨부 Benchmarking-Cleaning-and-Augmentation-yeji-hsd (1).zip의 src/run_backbone.py, src/evaluate.py, src/interventions/hsd.py 및 config/bpr.yaml을 수정 없이 실행했다. Git 이력이 없는 ZIP이므로 실행 코드의 Git 커밋은 **미확인**이며 ZIP·파일별 SHA-256으로 출처를 고정한다. HSD upstream commit 주장: `9c146a0829bdde98fcca7b3076fef40a00690580` (manifest 출처).
- BPR / CPU / embedding64 / Adam / lr0.001 / train_batch2048 / 최대300epochs / eval_step1 / stopping_step10 / 검증 NDCG@20 / full sort / export_batch512 / topk50 / ks10·20·50 / CPU 스레드2.
- 사용자의 승인으로 eval_batch_size만 YAML의4096에서 **22,878,976**으로 CLI override했다. best checkpoint Config에서도 이 값을 확인했다. 학습 음성 샘플 uniform 1개, weight_decay0, reproducibility=true, AMP=false.
- reg_weight=1e-5는 YAML 설정이다. RecBole1.2.1의 BPR.calculate_loss()는 BPRLoss만 계산하며 reg_weight를 참조하지 않는다. 실행 구현 자체를 보관한다.
- train/valid/test는 원래 제공된 고정 분할이다. benchmark_filename=['train','valid','test']가 적용되어 Config에 보이는 기본 RS 비율로 재분할하지 않는다. item_stats.csv의 편집 전 인기도/전체 상품/꼬리 구분을 평가에 사용한다.
- A–L의 보관 형식은 참고했으나, 예시 session_A의 eval_step5/stopping_step4/eval_batch4096과 본 실험 설정은 다르다. A–L과 동일한 학습 프로토콜이라고 주장하지 않는다.

## 가중치·추천과 Release

<!-- RELEASE_LINKS_START -->

- [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-amazon_cds_and_vinyl-bpr-s3)
- [hsd-cds-bpr-s3-best-epoch104.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-bpr-s3/hsd-cds-bpr-s3-best-epoch104.pth) — SHA-256 `2dd20aa948ef783b003d921a72d855ea5e1267a8f7a11d94cc199690e1aeeabc`, 163,783,675 bytes
- [reproduction.tar.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-bpr-s3/reproduction.tar.gz) — SHA-256 `cf07b54f5e82981af074ebb90adf8cbd9e6af3e093c042cb76238c3736d8dfc2`, 264,167 bytes
- [topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-bpr-s3/topk.csv.gz) — SHA-256 `0194715cdb427837a7658af49c608b7dcdfd1d71b48fa2a9fad8b2d99906b02d`, 50,381,783 bytes
- [train_edited.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-bpr-s3/train_edited.csv.gz) — SHA-256 `325de3468237ce077700ba074d2c81b93593ae0a8f339251462abe8ee189682b`, 17,497,042 bytes

첨부파일 4개 모두 실제 업로드 후 GitHub API로 다시 다운로드하여 원본과 SHA-256·크기가 일치함을 확인했다. upload-verification.json 참조.

<!-- RELEASE_LINKS_END -->

태그: `hsd-amazon_cds_and_vinyl-bpr-s3`. 첨부 대상: 실제 최적 BPR .pth, topk.csv.gz, train_edited.csv.gz, reproduction.tar.gz(실행 소스·원본 ZIP·YAML·실제 설정·재현 명령·환경 버전). 원본 데이터 4개는 제공된 전처리 데이터와 data-sha256.json으로 식별한다.

## 파일과 한계

README.md, metrics.csv, manifest.json, logs/, training-status.json, data-meta.json, data-sha256.json, edited-train-sha256.json, weights.json, release-assets.json, upload-verification.json, provenance/를 포함한다.
이 폴더는 이 채팅에서 확인한 CDS × BPR seed 3만 다룬다. 다른 데이터셋·백본의 전체 진행 상황은 이 채팅의 로컬 증거로 확인할 수 없어 미확인이다. 현재 작업 공간에 진행 중인 학습은 없다. HSD 정제 모델 체크포인트는 첨부되지 않았다.
