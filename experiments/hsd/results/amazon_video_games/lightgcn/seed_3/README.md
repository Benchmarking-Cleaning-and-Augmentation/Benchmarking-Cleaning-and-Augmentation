# Video Games · HSD · LightGCN · 학습 seed 3

학습·Top-50 생성·최종 테스트 K=10·20·50 평가를 모두 완료했다. HSD 정제 seed는 **1**, 백본 학습 seed는 **3**다.

## 최종 테스트 @20

| Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Gini@20 | Coverage@20 | Tail Recall@20 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.07929339 | 0.03504737 | 295.32600251 | 0.07700608 | 0.90904091 | 0.64309699 | 0.01352054 |

`metrics.csv`는 최종 결과 파일을 바이트 그대로 복사해 원래 숫자 문자열을 보존한다. 표만 소수점 8자리로 표시한다.

## 최적 모델과 실행 시간

- 최적 epoch **131** (RecBole의 0부터 시작하는 번호), 검증 **NDCG@20=0.0507**. 총 143 epoch 학습, 마지막 epoch 142.
- 실제 실행 시간 **8시간 16분 36초** (29795.929573755초). HSD 재사용 4.339671초, 학습·검증·최적 가중치 복원·추천 생성 합 29778.168441초, 최종 평가 13.421462초.
- 원래 드라이버는 학습과 추천 생성 시간을 분리 측정하지 않았다. 중단 대기와 실패한 이전 시도는 위 시간에서 제외한다.
- 원본 timing·명령은 [provenance/timing.json](provenance/timing.json), 성공 상태는 [training-status.json](training-status.json)에 보존했다.

## 삭제 데이터와 두 종류의 seed

- 요청 삭제율 5%, 실제 삭제 **31,253 / 625,062 = 4.9999840016%**. 편집 전 train 625,062행, 편집 후 **593,809행**; 추가된 상호작용 없음.
- 첨부 `hsd_prepared_video_games.zip`의 정제 데이터(생성 seed 1)를 **`src/interventions/hsd.py --reuse_from ... --budget_frac 0.05 --seed 1`**로 별도 run 폴더에 재사용했다. 원본 manifest의 train 해시·예산·정제 버전 검사를 통과했다.
- 백본 seed 1·2·3은 **완전히 동일한 HSD 편집 train**을 공유한다. SHA-256: `4b4af59271a24bf022478c2796f118d02bd3b2ff5a4b2f81e8d77cfc68fdb7c6`.
- seed 2·3의 통합 실험 manifest `seed`는 백본 반복 seed이며, 별도의 `hsd_seed=1`이 정제 seed다. 정제 재사용 직후의 로그에도 원래 HSD seed 1이 남아 있다. seed 1의 원본 manifest에는 별도 `hsd_seed`가 없으나 재사용 명령·첨부 manifest·동일 데이터 해시로 확인했다.
- HSD 정제는 이 채팅에서 재학습하지 않았다. 첨부 manifest에 HSD 8 epoch, GRU4Rec, batch 256, max_len 50, CPU로 기록돼 있으나 **HSD 정제 모델 가중치는 제공되지 않아 미확인**이다. LightGCN 백본 가중치와 혼동하지 않는다.

## 실제 학습·평가 설정과 코드 출처

- `config/lightgcn.yaml`, LightGCN, CPU, seed 3, embedding 64, graph layers 2, reg_weight 1e-4, Adam lr 0.001, batch 2048, eval batch 4096, 최대 300 epoch, eval_step 1, stopping_step 10, 검증 NDCG@20 선택, export_batch 512, Top-50, 최종 ks 10·20·50, CPU 스레드 4.
- 고정 train/valid/test는 `benchmark_filename`으로 전달했다. RecBole 설정의 기본 `RS` 값으로 재분할하지 않았다. `use_gpu=true`라는 RecBole 기본 키가 남아 있지만 실제 device는 `cpu`이며 PyTorch CPU 빌드를 사용했다.
- 이 채팅에 첨부된 **yeji 코드 ZIP**이 실제 실행 소스다. ZIP에는 Git 이력이 없어 원래 실행 소스의 Git commit은 미확인이다. 정확한 ZIP·소스 해시와 현재 yeji `b473b6d560a6ea62e7663c5b63d0a4ad752084c7` 파일 비교는 [provenance/source.json](provenance/source.json)에 있다.
- 현재 브랜치에 없는 HSD adapter는 `provenance/source/src/interventions/hsd.py`와 Release의 원본 코드 ZIP에 보존한다. HSD upstream 고정 commit은 `9c146a0829bdde98fcca7b3076fef40a00690580`이다.
- 전체 checkpoint 내부 설정은 [provenance/resolved-config.json](provenance/resolved-config.json), 런타임 버전은 [provenance/runtime.json](provenance/runtime.json)에 있다.

## 검증과 Release

- checkpoint 내부 model/seed/epoch/검증 점수, manifest, 원본 metrics 행과 최적 가중치 복원 로그를 대조했다.
- 전체 **94,762명 × 50 = 4,738,100행**에 대해 사용자·순위·중복 아이템을 검사했다. 사용자 순서 전역에서 고른 64명의 추천 3,200행을 해당 checkpoint로 다시 생성해 **정확히 일치**함을 확인했다. 전체 사용자의 checkpoint 재생성을 했다는 의미는 아니다.
- 기존 Top-50에서 최종 테스트 전체 지표를 다시 계산해 원본 CSV와 비교했다. 최대 절대 차이 2.8421709430404007e-14, 비교 허용오차 rtol=1e-14 / atol=1e-15 이내다. 원본 metrics 숫자는 수정하지 않았다.
- Release 태그: `hsd-amazon_video_games-lightgcn-s3`. 업로드된 모든 첨부파일을 다시 내려받아 원본 SHA-256·바이트 수와 일치함을 확인했다. 실제 링크는 아래에 기록한다.
- `weights.json`은 JSON 배열이다. Top-50에 사용한 최적 **LightGCN** checkpoint와, 제공되지 않은 **HSD 정제 모델**을 별도 항목으로 표기한다.

## 보관 파일

README.md, metrics.csv, manifest.json, manifests/, logs/, training-status.json, data-meta.json, data-sha256.json, edited-train-sha256.json, weights.json, release-assets.json, provenance/.
대용량 최적 `.pth`, `topk.csv.gz`, `train_edited.csv.gz`, 원본 실행 소스·실제 설정 묶음은 seed별 Release 첨부파일로 보관한다.

seed 3은 최초 시도가 epoch 23 후 중단됐다. 해당 기록은 provenance/interrupted-attempt/에 보존했다. 여기 보고한 최종 결과는 seed 3으로 epoch 0부터 새로 시작해 완료한 실행이며, 중간 checkpoint RNG 재초기화 재개의 결과가 아니다. 중단된 checkpoint는 최종 Top-50에 쓰지 않아 Release 대상에서 제외했다.

## 업로드와 다운로드 검증 결과

- [seed 3 Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-amazon_video_games-lightgcn-s3)
- [LightGCN-Nov-18-2026_12-30-01.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-lightgcn-s3/LightGCN-Nov-18-2026_12-30-01.pth) — 123,274,835 bytes, SHA-256 `d6ce9ccb7f905cef5da7f8ea9bfabe33a03caa208d8e04859093e0204be4a709`; 다운로드 대조 통과.
- [reproduction-config.tar.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-lightgcn-s3/reproduction-config.tar.gz) — 224,288 bytes, SHA-256 `912db33114c90f60dfc51bfb412ea3f7cf9b73f330a49a79e361b39e6b3653e1`; 다운로드 대조 통과.
- [topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-lightgcn-s3/topk.csv.gz) — 39,585,379 bytes, SHA-256 `a2f296c74bb6dab5ef35e3097012813adb5866a1b97052dfa7e1caf64dd81790`; 다운로드 대조 통과.
- [train_edited.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-lightgcn-s3/train_edited.csv.gz) — 9,753,518 bytes, SHA-256 `0c07edade8956e28607c2aa01721d1efe45187c7f5722cc16a7c6fed3abe4613`; 다운로드 대조 통과.
- [SHA256SUMS](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/hsd-amazon_video_games-lightgcn-s3/SHA256SUMS) — 357 bytes, SHA-256 `1b8570216221219ac8a5bdf033248fc88e78e501b48d353a9fc985650c8b3b00`; 다운로드 대조 통과.

전체 검증 기록: [provenance/release-download-verification.json](provenance/release-download-verification.json). HSD 정제 모델 가중치는 제공되지 않았으므로 업로드됐다고 주장하지 않는다.
