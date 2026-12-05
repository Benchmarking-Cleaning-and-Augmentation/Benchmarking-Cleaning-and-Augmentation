# CDS & Vinyl · HSD · SASRec · seed 2

완료: 학습, 최적 모델 복원, Top-50 생성 및 최종 테스트 K=10·20·50 평가가 모두 성공했다. metrics.csv는 원본 최종 CSV를 바이트 단위로 복사해 원래 정밀도를 유지했다.

## 테스트 @20

| 백본 | Recall | NDCG | ARP | APLT | Gini | Coverage | Tail Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| SASRec | 0.13162355904291387 | 0.06769224118966709 | 73.81533630404599 | 0.2813135716361523 | 0.7589980811428616 | 0.9197157882958488 | 0.05780618139803582 |

## 최적 모델과 실행 시간

최적 epoch(index 0부터): **121** (122번째), 검증 NDCG@20: **0.0554**. checkpoint 내부 seed/epoch, manifest, 원본 CSV, 최적 복원 로그와 파일 SHA-256을 provenance/seed-verification.json에서 대조했다. 복구용 마지막 checkpoint를 최적 모델로 대체하지 않았다.

기록된 실행 시간 합계(하한): 482953.0397849411초.

일부 중단된 partial epoch와 초기 전처리 시간은 완전히 기록되지 않았다. 위 하한을 정확한 전체 CPU 시간으로 해석하면 안 된다. provenance/timing.json과 전체 시도별 로그를 보존했다.

## 조건·데이터·시드·출처

- 데이터셋 amazon_cds_and_vinyl, SASRec, CPU, HSD 정제 생성 seed **2**, 백본 학습 seed **2**.
- 삭제 요청 비율 **0.05**, 실제 **65,251건 / 1,305,012 = 0.05000030651059147**, 편집 전 train **1,305,012행**, 편집 후 **1,239,761행**. valid/test 각각 123,876행이며 원본 분할·item_stats를 유지했다.
- `src/interventions/hsd.py --reuse_from`으로 준비된 HSD 편집 결과를 별도 run으로 복사했고 편집 CSV SHA-256은 `887a49c239ed8db4fe1cd253a0a5779a58f5341c330085bbe84f7559d1ddd424`이다. 이 채팅에서 이 편집 파일을 사용하는 것으로 확인된 백본 학습 seed는 [2]이다. 다른 채팅/백본의 공유 여부는 미확인이다.
- HSD 공식 variant official_hsd_fixed_budget_v1, upstream commit `9c146a0829bdde98fcca7b3076fef40a00690580`, GRU4Rec, CPU, epochs8/batch256/max_len50. 이 채팅에서 해당 seed로 HSD 정제 학습 8 epochs를 수행했고 생성 로그와 정제 가중치를 별도로 보존했다.
- 실제 SASRec: config/sasrec.yaml, 최대300epochs, eval_step **1**, stopping_step **10**, train_batch2048/eval_batch4096, export_batch512, hidden/embedding64, inner256, layers2/heads2, dropout0.5, max_len50, lr0.001, CE loss, negative sampling 없음, validation NDCG@20 선택, Top-50, 최종 K10/20/50.
- A–L의 파일 보관 형식만 참고했다. A–L의 eval_step5/stopping_step4를 이 실험에 적용하거나 실제 설정을 그 값으로 바꾸지 않았다.
- 실행 코드는 사용자 첨부 yeji-hsd ZIP이다. 코드 ZIP에는 Git 이력이 없어 GitHub 브랜치 커밋을 학습 코드 커밋으로 주장하지 않는다. 원본 ZIP·실제 실행 파일 SHA-256 및 현재 yeji 코드와의 차이는 provenance/code-source.json에 기록했다.

HSD 정제 모델의 복구 가중치는 hsd-weights.json에 cleaning_model 역할로 분리했다. weights.json에는 Top-50 생성에 실제 사용한 추천 백본 최적 가중치만 기록했다.

초기 재개 이력: 첫 epoch부터 모델·optimizer·난수·loader 상태를 저장하며 복원했다.

## 가중치·Top-50·편집 train·재현 설정 Release

게시 및 재다운로드 SHA-256 검증 완료: [hsd-amazon_cds_and_vinyl-sasrec-s2](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-amazon_cds_and_vinyl-sasrec-s2). 압축 Top-50과 편집 train은 압축 해제 후에도 원본 SHA-256과 일치했다. 전체 파일별 검증은 release-verification.json에 기록했다.

- [HSD-cleaner-recovery.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-sasrec-s2/HSD-cleaner-recovery.pth) — SHA-256 `8ed999d004c53da8d5dc822812dc229ff1a7dee5556852797c7488def92b1de2`
- [SASRec-best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-sasrec-s2/SASRec-best.pth) — SHA-256 `beb4bc5e4a4491cd203af0945e38ec3af0af2a856459cfff71a3faa183296832`
- [SHA256SUMS.txt](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-sasrec-s2/SHA256SUMS.txt) — SHA-256 `95cdbdb049f08c79f06dc7b3f043f028f21e173086b89a2da67c4a800197345e`
- [reproduction-config-and-code.zip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-sasrec-s2/reproduction-config-and-code.zip) — SHA-256 `39aa9def72463bc076a42912c9ca406ce2eb9aa1bd9eae6f81d7245f61305760`
- [topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-sasrec-s2/topk.csv.gz) — SHA-256 `db3f4dfbc21354ef4d479bd8a0e0bbf6fe43eee7251f6afa8983b96a45ef3c3f`
- [train_edited.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_cds_and_vinyl-sasrec-s2/train_edited.csv.gz) — SHA-256 `22e781b7b7fdc215f102cbac8ba59ca90035500784bea9fc215bb6aebe1fb304`

## 보관 파일

README.md, metrics.csv, manifest.json, logs/, training-status.json, data-meta.json, data-sha256.json, edited-train-sha256.json, weights.json(JSON 배열), hsd-weights.json, downloads.json, release-verification.json, provenance/를 보존했다. 대용량 데이터와 가중치는 Git 트리가 아닌 seed별 Release에 분리했다.
