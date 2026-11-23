# CDS & Vinyl · Session K · seed 1

담당: **random_drop × SASRec**, seed 1. 관측: 2026-11-20T15:28:09.775564+09:00 (한국 시간).

## 상태

| 백본 | 상태 | 로그에 기록된 고유 epoch 수 | 최고 epoch | 검증 NDCG@20 | 최종 테스트 |
|---|---|---:|---|---:|---|
| SASRec | 완료 | 155 | 130번째 (코드 index 129) | 0.0551 | 완료 |

현재 최고 epoch는 최종 선택 모델이다.
정상 실행 여부는 상태 JSON뿐 아니라 실제 프로세스 명령과 산출물로 확인했다. 프로세스 실행 중: False.
기존 CDS 최종 결과 재사용 0건 / 신규 담당 조건 1건.

## 최종 테스트 지표 @20

| 백본 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Gini@20 | Coverage@20 | Tail Recall@20 |
|---|---|---|---|---|---|---|---|
| SASRec | 0.13145403467984113 | 0.06712191338250018 | 72.43566631147276 | 0.29455947883367245 | 0.7506119031190499 | 0.9294841669464026 | 0.05906990179087233 |


`metrics.csv`는 K=10·20·50의 전 지표 열을 포함한다.
완료된 테스트 CSV를 바이트 그대로 복사했으며 반올림/재직렬화하지 않았다.

## 소요 시간

로그에 기록된 완료 epoch 학습 309692.05초, 검증 1630.38초,
합계 **311322.43초 (86시간 28분 42초)**.
재개하면서 다시 계산한 epoch 시간도 포함한다. 환경 중단 대기·전처리·로그에 없는 부분 epoch는 제외한다.
실험 완료.

## 조건·재개 이력

- 원본 train 1,305,012행, valid/test 각 123,876행, item_stats 89,370행. 원본 split·인기도 통계·메타데이터 무변경 확인.
- 윤지 `src/intervene.py --method random_drop --budget_frac 0.05 --seed 1`: 요청·실제 제거 모두 65,251건, 편집 후 1,239,761행. 편집 파일은 재생성하지 않았다.
- CPU 4 threads, seed 1, 최대 총 300 epochs, eval_step 5, stopping_step 4, valid NDCG@20 선택, topk 50, 최종 ks 10/20/50.
- 학습배치 2048 / 평가배치 4096 / export batch 512 / 최대 history 50. 임의 설정 축소 없음.
- 공통 학습·평가/YAML은 첨부 CoSeRec 소스를 기반으로 한다. 출처 commit은 sources.json의 선언이며 ZIP에 Git 이력이 없어 독립 검증하지 못했다.
- random_drop으로 5명 각각의 train 3행이 전부 제거돼 원본 sequences.py 검사가 실패했다. 사용자 지시로 yeji sequences.py를 그대로 사용했다. 테스트 123,876명 전원; valid 시퀀스는 선행 이력이 없는 5명을 제외한 123,871명.
- 20 epoch 후 환경 중단 → 저장된 index19 가중치에서 index20부터 재개했다. 이후 index29까지 로그가 남았지만 다시 환경 중단됐다.
- 두 번째 재개는 보존된 최고 index24(25번째, 검증0.0534)에서 **index25부터**이다. index25~29의 마지막 모델 상태가 없어 이 5개 epoch를 다시 계산한다. 최대300은 전체 epoch 상한이다.
- 예전 체크포인트에는 RNG 상태가 없어 seed1 재초기화 흐름을 사용했으며 중단 없는 실행과 비트 단위로 같지 않다.
- 사용자 승인 재개 CLI/로더만 학습 진입부에 추가했다. 앞으로 기존 5-epoch 검증 직후 `recovery/latest.pth`에 마지막 모델·optimizer·patience·RNG·가능한 loader generator를 저장한다. 최종 추천에 쓰는 best 가중치와 복구용 latest 가중치를 구분한다.
- 영민 프로토콜의 원본 run_experiments.py는 미완료 실행을 처음부터 재시작하므로 이번 체크포인트 재개에는 기존 재개 확장을 사용했다. 다른 조건은 실행하지 않는다.
- 명령·소스 SHA-256·코드와 YAML은 provenance/, 원본 실패/재개를 포함한 실제 로그는 logs/에 있다.

## 가중치·Top-50

`weights.json`은 JSON 배열이며 원소 키는 `backbone`, `checkpoint`, `bytes`, `sha256`, `local_path`이다.
Top-50에 실제 사용한 최적 파일만 기록한다. 현재 항목 수: 1.
Top-50 생성 로그와 최적 checkpoint epoch를 확인했다.

최종 최적 체크포인트:

- 위치: `/workspace/cds_k/run/random_drop-5pct-SASRec-s1/recbole_ckpt/SASRec-Nov-17-2026_16-04-52.pth`
- 별도 다운로드: `/workspace/downloads/session_K/SASRec_best_final.pth`
- 크기: 69926679 bytes
- SHA-256: `3e44bfa3222a0ef4de187b9afdad62a712f7b89b824b2a434ac6013f364eb95a`
- 저장 epoch: index 129 (130번째).
- 실제 .pth와 Top-50은 결과 폴더 ZIP에 넣지 않고 별도 다운로드로 보존한다.
- Top-50 파일: /workspace/downloads/session_K/SASRec_topk.csv.

복구용 최신 파일이 생기면 `/workspace/cds_k/run/random_drop-5pct-SASRec-s1/recovery/latest.pth`에 보존되며 `training-progress.json`에 기록된다.
best 모델과 별개이므로 weights.json에 넣지 않는다.

## 분할 가중치 복원

최적/후보 .pth 전체 파일과 24 MiB 분할본을 별도로 제공한다. 분할본 3개와 SHA256SUMS, restore-checkpoint.sh를 같은 폴더에 받은 뒤 실행한다.

```sh
sh restore-checkpoint.sh
```

명시한 part 순서로 결합해 SHA-256을 검증한다. 전체 .pth를 받았다면 분할본은 필요 없다.

## 구조와 누락

경로: `experiments/amazon_cds_and_vinyl/results/session_K/`.
`data-meta.json`은 원본 meta.json의 바이트 복사이며, `data-sha256.json`은 입력 파일명→SHA-256 매핑이다.
`manifests/SASRec.json`은 원본 편집 manifest, `SASRec.progress.json`은 실행 상태의 별도 보충 기록이다.

- 첨부 youngmin_protocol_only.zip에 session_D/ 실물과 Git 이력이 없어 참조 폴더의 실제 내용과 브랜치를 확인할 수 없음.
- GitHub youngmin 브랜치에서도 session_D 경로는 API 조회 기준 존재하지 않았다. 요청된 파일 구성과 기존 seed 1 기록을 따라 정리했다.

## GitHub Release

[Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-session-K-random-drop-SASRec-seed1) · [최적 가중치](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-session-K-random-drop-SASRec-seed1/K_seed1_SASRec_best_epoch129.pth) · [Top-50 CSV gzip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/cds-session-K-random-drop-SASRec-seed1/K_seed1_SASRec_topk.csv.gz)

가중치 SHA-256: `3e44bfa3222a0ef4de187b9afdad62a712f7b89b824b2a434ac6013f364eb95a`.
