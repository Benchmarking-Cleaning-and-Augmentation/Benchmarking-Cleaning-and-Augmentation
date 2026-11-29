# CDS & Vinyl · HSD · SASRec · seed 1

완료: 학습, 최적 모델 복원, Top-50 생성 및 최종 테스트 K=10·20·50 평가가 모두 성공했다. metrics.csv는 원본 최종 CSV를 바이트 단위로 복사해 원래 정밀도를 유지했다.

## 테스트 @20

| 백본 | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| SASRec | 0.13003325906551713 | 0.06702057281458468 | 73.41173915851337 | 0.28433110529884725 | 0.7628873847985949 | 0.9154302338592368 | 0.05885326400924321 |

## 최적 모델과 실행 시간

최적 epoch(index 0부터): **67** (68번째), 검증 NDCG@20: **0.0535**. checkpoint 내부 seed/epoch, manifest, 원본 CSV, 최적 복원 로그와 파일 SHA-256을 provenance/seed-verification.json에서 대조했다. 복구용 마지막 checkpoint를 최적 모델로 대체하지 않았다.

기록된 실행 시간 합계(하한): 236751.77814538198초. 최초 시작부터 완료까지 벽시계 경과: 888082.737948초(중단·대기 포함). HSD 재사용 9.856587032000007초, 최종 평가 단계 30.008883603999493초. 첨부 HSD 모델의 원래 학습 시간은 미확인이다.

일부 중단된 partial epoch와 초기 전처리 시간은 완전히 기록되지 않았다. 위 하한을 정확한 전체 CPU 시간으로 해석하면 안 된다. provenance/timing.json과 전체 시도별 로그를 보존했다.

## 조건·데이터·시드·출처

- 데이터셋 amazon_cds_and_vinyl, SASRec, CPU, HSD 정제 생성 seed **1**, 백본 학습 seed **1**.
- 삭제 요청 비율 **0.05**, 실제 **65,251건 / 1,305,012 = 0.05000030651059147**, 편집 전 train **1,305,012행**, 편집 후 **1,239,761행**. valid/test 각각 123,876행이며 원본 분할·item_stats를 유지했다.
- `src/interventions/hsd.py --reuse_from`으로 준비된 HSD 편집 결과를 별도 run으로 복사했고 편집 CSV SHA-256은 `c75013c5858f2c9e9bba8d0259b4d20b734352a51442ed85dd1847e09cd0eb3f`이다. 이 채팅에서 이 편집 파일을 사용하는 것으로 확인된 백본 학습 seed는 [1]이다. 다른 채팅/백본의 공유 여부는 미확인이다.
- HSD 공식 variant official_hsd_fixed_budget_v1, upstream commit `9c146a0829bdde98fcca7b3076fef40a00690580`, GRU4Rec, CPU, epochs8/batch256/max_len50. seed1 생성 설정은 첨부 manifest에서 확인했으며 이 채팅에서 정제 모델을 다시 학습한 것으로 주장하지 않는다.
- 실제 SASRec: config/sasrec.yaml, 최대300epochs, eval_step **1**, stopping_step **10**, train_batch2048/eval_batch4096, export_batch512, hidden/embedding64, inner256, layers2/heads2, dropout0.5, max_len50, lr0.001, CE loss, negative sampling 없음, validation NDCG@20 선택, Top-50, 최종 K10/20/50.
- A–L의 파일 보관 형식만 참고했다. A–L의 eval_step5/stopping_step4를 이 실험에 적용하거나 실제 설정을 그 값으로 바꾸지 않았다.
- 실행 코드는 사용자 첨부 yeji-hsd ZIP이다. 코드 ZIP에는 Git 이력이 없어 GitHub 브랜치 커밋을 학습 코드 커밋으로 주장하지 않는다. 원본 ZIP·실제 실행 파일 SHA-256 및 현재 yeji 코드와의 차이는 provenance/code-source.json에 기록했다.

HSD 정제 모델의 가중치는 첨부되지 않아 미확인이다. hsd-weights.json은 빈 배열이며 추천 백본 가중치와 혼동하지 않는다.

초기 재개 이력: The first resume used an epoch-23 checkpoint without RNG state and reinitialized seed 1. Subsequent resumes restore RNG and data-loader generators. The run is not guaranteed bit-identical to an uninterrupted original seed-1 run.

## 가중치·Top-50·편집 train·재현 설정 Release

게시 및 재다운로드 SHA-256 검증 완료: [hsd-amazon_cds_and_vinyl-sasrec-s1](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-amazon_cds_and_vinyl-sasrec-s1). 압축 Top-50과 편집 train은 압축 해제 후에도 원본 SHA-256과 일치했다. 전체 파일별 검증은 release-verification.json에 기록했다.

- [SASRec-resumed-best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-sasrec-s1/SASRec-resumed-best.pth) — SHA-256 `9d4586c6f44bfcb4ca6c0929894673fc0cea6a502d26eaa4f6189cfd9eed5990`
- [SHA256SUMS.txt](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-sasrec-s1/SHA256SUMS.txt) — SHA-256 `fdeaddfc4c2807437b0c90a6193ff83563fef487f64275a6d9fffe8d86b8a569`
- [reproduction-config-and-code.zip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-sasrec-s1/reproduction-config-and-code.zip) — SHA-256 `4c078c3cbd938ab954735a021f34f71777cdc387f51ccaf597924605b1d28a06`
- [topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-sasrec-s1/topk.csv.gz) — SHA-256 `a995f6c839f4bfb445f1f61112870cd5fae44184c43c15115cbcf068e752ce6c`
- [train_edited.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-sasrec-s1/train_edited.csv.gz) — SHA-256 `325de3468237ce077700ba074d2c81b93593ae0a8f339251462abe8ee189682b`

## 보관 파일

README.md, metrics.csv, manifest.json, logs/, training-status.json, data-meta.json, data-sha256.json, edited-train-sha256.json, weights.json(JSON 배열), hsd-weights.json, downloads.json, release-verification.json, provenance/를 보존했다. 대용량 데이터와 가중치는 Git 트리가 아닌 seed별 Release에 분리했다.
