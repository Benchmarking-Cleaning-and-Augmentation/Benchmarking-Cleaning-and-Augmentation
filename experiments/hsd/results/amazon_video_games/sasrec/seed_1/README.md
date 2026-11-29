# Amazon Video Games · HSD × SASRec · seed 1

상태: **completed**. 기존 실험의 학습·Top-50 생성·최종 테스트 성공과 실제 최적 가중치를 재검증한 보관본입니다. 업로드 작업에서 모델을 새로 학습하지 않았습니다.

| 백본 | 상태 | recall@20 | ndcg@20 | arp@20 | aplt@20 | tail_recall@20 | tail_recall_support@20 | gini@20 | coverage@20 |
|---|---|---|---|---|---|---|---|---|---|
| SASRec | completed | 0.14168126464194508 | 0.06680291936813719 | 288.9313110740592 | 0.15212796268546463 | 0.03983937135263188 | 34614.0 | 0.8985253456498032 | 0.6817116976417305 |

전체 테스트 K=10·20·50의 24개 지표는 [metrics.csv](metrics.csv)에 원래 CSV 문자열 정밀도로 보존했습니다. 테스트 사용자 94,762명 전원, Top-50 총 4,738,100행입니다.

## Seed와 HSD 정제 데이터

- 데이터셋 `amazon_video_games`, 백본 `SASRec`, **백본 학습 seed 1**, **HSD 정제 데이터 생성 seed 1**.
- 첨부 `hsd_prepared`를 `src/interventions/hsd.py --reuse_from`으로 재사용했습니다. 실제 명령은 [training-status.json](training-status.json)의 `commands.hsd_reuse`와 [HSD 재사용 로그](logs/hsd-reuse.log)에 있습니다.
- 요청 삭제율 5%: `round(625062 × 0.05) = 31253`건. 실제 삭제 **31,253건**, 추가 0건, 실제 비율 **0.04999984001587042565377514551** (약 4.999984001587%). 전체 행의 multiset 차이로 확인했습니다.
- train **625,062 → 593,809행**. valid/test 각 94,762행, item_stats 25,612행. 원본 입력의 SHA-256은 [data-sha256.json](data-sha256.json), 메타데이터는 [data-meta.json](data-meta.json)에 있습니다.
- 편집 train SHA-256: `4b4af59271a24bf022478c2796f118d02bd3b2ff5a4b2f81e8d77cfc68fdb7c6`. **SASRec seed 1·2·3이 이 파일을 바이트 단위로 동일하게 공유**합니다. [edited-train-sha256.json](edited-train-sha256.json)
- 원본 [manifest.json](manifest.json)의 `seed=1`은 HSD 정제 seed입니다. 백본 학습 seed는 manifest의 `backbone_seed=1` 및 실제 `.pth`의 `config.seed=1`로 확인했습니다. 결과 표의 `seed`는 백본 학습 seed로 명확히 기록하고 `hsd_seed=1`을 별도로 추가했습니다. 원본 CSV는 [provenance/metrics-original.csv](provenance/metrics-original.csv)에 그대로 있습니다.

## 학습·추천·평가

- 학습 완료 epoch 수 **28**. 최적 epoch **16 (0부터 시작) / 17번째 (1부터 시작)**.
- 최적 검증 **NDCG@20=0.0607**. 최종 테스트 수치는 위 표이며 검증 점수와 구분합니다.
- `config/sasrec.yaml`, `--backbone SASRec --seed 1 --device cpu --topk 50`; 최종 `src/evaluate.py --ks 10 20 50`.
- 실제 설정: CPU, CE loss, negative sampling 없음, embedding/hidden 64, inner 256, layer/head 2/2, dropout 0.5/0.5, max_len 50, learning_rate 0.001, train/eval batch 2048/4096, 최대 300 epoch, eval_step 1, stopping_step 10, valid_metric NDCG@20. 동점도 최적을 갱신하며 미갱신 횟수가 10을 초과하면 종료합니다.
- `benchmark_filename=[train, valid, test]`로 주어진 고정 split을 사용합니다. 직렬화된 `eval_args.split.RS` 기본값으로 다시 나누지 않습니다. 실제 장치는 `cpu`이며 Config의 `use_gpu=True` 기본 필드와 별도로 기록합니다.
- 전체 실제 설정은 [provenance/resolved-checkpoint-config.json](provenance/resolved-checkpoint-config.json), 사용 YAML은 [provenance/config/sasrec.yaml](provenance/config/sasrec.yaml)에 있습니다.

## 실행 시간과 중단 이력

- HSD 파일 재사용: 3.527034초.
- 학습 + 최적 가중치 복원 + 추천 생성/저장: **5시간 46분 40.187초**.
- 최종 테스트 평가: **11.967745초**.
- 기록된 파이프라인 합계: **5시간 46분 55.681초**.
- 학습과 추천 생성은 하나의 명령으로 계측돼 별도 생성 시간은 **미확인**입니다. seed 2는 이전 세션의 완료된 학습·검증 시간과 재개 명령 시간을 합산했으며, 연결 중단·폐기된 첫 시도·저장 전 유실된 부분 epoch·이전 전처리 시간은 제외합니다. 이 값을 처음부터 종료까지의 연속 wall time으로 해석하지 않습니다. [provenance/timing.json](provenance/timing.json)
- seed 1은 원래 CLI를 직접 실행했습니다. seed 2·3의 별도 wrapper는 원래 `Trainer.fit`을 호출하며 모델·옵티마이저·난수·loader generator·조기 종료 상태를 매 epoch 저장합니다. seed 2는 과거 중단 시도를 폐기한 뒤 처음부터 다시 실행했고, 이후 완료된 38 epoch 상태에서 정확히 재개했습니다. 작은 실제 SASRec 검증에서 저장 기능 유무 및 강제 중단/복원 모두 가중치와 Top-K가 동일했습니다.

## 가중치·코드 출처 및 검증

- [weights.json](weights.json)은 **추천 백본 SASRec**의 최적 가중치 JSON 배열입니다. 실제 선택 파일 `SASRec-Nov-16-2026_04-47-55.pth`, 20,960,663 bytes, SHA-256 `88545a47e0ee20020373832e1af4750f93c88a383e88b0854eea3c7b92f27313`.
- **HSD 정제 모델 가중치: 미제공/미확인**. 첨부 `hsd_prepared`에는 train_edited.csv와 manifest.json만 있었습니다. SASRec `.pth`를 HSD 모델 가중치로 표시하지 않습니다. HSD의 GRU4Rec 하위 모델 정보와 8 epoch 설정은 첨부 manifest의 선언값이며 정제 모델 자체의 재학습/가중치 재검증은 수행하지 않았습니다.
- 실행 코드 출처는 첨부 `Benchmarking-Cleaning-and-Augmentation-yeji-hsd (1).zip`이며 ZIP SHA-256은 `e06f984562f09216cbd8b8d02eb6e7b1b2d8d1309290559244bf7267ba0676df`입니다. 실제 src/config 파일이 ZIP과 동일함을 확인했습니다. **역사적 학습 Git commit은 미확인**입니다. 업로드 commit을 학습 당시 commit으로 주장하지 않습니다. HSD upstream 선언 commit은 `9c146a0829bdde98fcca7b3076fef40a00690580`입니다.
- 기존 `yeji`의 A–L 보관 형식 중 `experiments/amazon_cds_and_vinyl/results/session_H/seed_2`를 참고했습니다. 형식 참고 commit은 `b473b6d560a6ea62e7663c5b63d0a4ad752084c7`입니다. [provenance/sources.json](provenance/sources.json)
- 체크포인트의 seed·best epoch·검증 점수, 원본 manifest·로그·결과 행을 대조했습니다. **최적 `.pth`로 테스트 사용자 전원의 Top-50을 다시 생성해 기존 topk.csv와 바이트 단위로 동일함을 확인**했습니다. 기존 Top-50에서 K=10·20·50 지표를 재계산했을 때 24개 지표의 CSV 문자열도 모두 같았습니다. [체크포인트 검증](provenance/checkpoint-verification.json) · [지표 검증](provenance/metrics-verification.json)

[실행 코드와 yeji 참고 커밋 비교](provenance/source-vs-yeji-reference.json): run_backbone.py·evaluate.py·metrics.py·sequences.py·_compat.py·sasrec.yaml은 참고 커밋과 동일합니다. HSD adapter hsd.py는 참고 커밋에 없으며 실제 첨부 ZIP에 보존했습니다.

## GitHub Release

[seed 1 Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-amazon_video_games-sasrec-s1)

가중치·Top-50·편집 train·실제 설정·소스 보관본은 아래 첨부파일에 있습니다. 현재 업로드 후 재다운로드 SHA-256 검증 상태: **모든 파일 일치**. 검증 기록은 [asset-verification.json](asset-verification.json)에 보관합니다.

- [SASRec-best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-sasrec-s1/SASRec-best.pth) · 20,960,663 bytes · SHA-256 `88545a47e0ee20020373832e1af4750f93c88a383e88b0854eea3c7b92f27313`
- [reproduction.tar.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-sasrec-s1/reproduction.tar.gz) · 2,020,602 bytes · SHA-256 `6f97d19b88fede8daa28a29d712074bd949061bc34cc3178d45a3707c33caa30`
- [resolved-training-config.json](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-sasrec-s1/resolved-training-config.json) · 3,468 bytes · SHA-256 `92f9e05a0fe241372e636978214bd78276878d374e5ed0718b7e5e4ba90b2a53`
- [sasrec.yaml](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-sasrec-s1/sasrec.yaml) · 1,506 bytes · SHA-256 `c42db96cd254cae5a80c00c5d1dd28dee2da0c4410fd1d2b8dced0363e237e10`
- [topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-sasrec-s1/topk.csv.gz) · 39,262,589 bytes · SHA-256 `0373c6b49d61733fb297c86687c401298febde2a3b8dc45096df00157c9b401d`
- [train_edited.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-sasrec-s1/train_edited.csv.gz) · 9,753,518 bytes · SHA-256 `0c07edade8956e28607c2aa01721d1efe45187c7f5722cc16a7c6fed3abe4613`
- [SHA256SUMS.txt](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-sasrec-s1/SHA256SUMS.txt) · 506 bytes · SHA-256 `f2da0f864fad4106abeccf1218007f740b2d54718595c82e61d6e821c403446a`

`reproduction.tar.gz`에는 실제 첨부 소스 ZIP, 사용 YAML/체크포인트 설정, token mapping, 라이브러리 버전과 해시가 있습니다. 원본 prepared valid/test/item_stats는 data-sha256.json에 맞는 별도 입력이 필요합니다.

Release 발행 후에도 7개 첨부파일을 다시 내려받아 크기와 SHA-256을 확인했습니다. [발행·다운로드 검증 기록](publication-verification.json)에 실제 링크와 Release 태그의 커밋을 보관합니다.
