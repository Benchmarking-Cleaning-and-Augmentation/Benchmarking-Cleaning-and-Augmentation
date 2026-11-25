# CDS & Vinyl · 담당 J · CoSeRec 삽입 전용 × SASRec

상태: **완료**. 정리 시각(KST): 2026-11-24T11:23:53.976629+09:00. 완료 1 / 진행 0 / 실패 0 / 중단 0건.
현재 epoch 194, 마지막 완료 epoch 194. 모든 epoch는 0부터 번호를 부여합니다.
테스트 결과는 학습·Top-50 내보내기·최종 평가가 모두 성공한 백본만 포함합니다.

## 최종 테스트 @20

| 백본 | 상태 | Recall@20 | NDCG@20 | ARP@20 | APLT@20 | Gini@20 | Coverage@20 | Tail Recall@20 |
|---|---|---|---|---|---|---|---|---|
| SASRec | 완료 | 0.13467499757822338 | 0.06977711502116711 | 69.71566970196002 | 0.3012411605153541 | 0.7416701663691796 | 0.9350453172205438 | 0.061922299248989024 |

`metrics.csv`는 완료 시 원래 최종 테스트 CSV를 바이트 그대로 복사합니다. K=10·20·50의 Recall, NDCG, ARP, APLT, Tail Recall, Tail Recall Support, Gini, Coverage 및 사용자 수를 원래 정밀도로 보존합니다.

## 모델 선택과 소요 시간

| 백본 | 최종 최적 epoch (0-based) | 검증 NDCG@20 |
|---|---|---|
| SASRec | 169 | 0.0575 |

학습 로그에 완료 기록된 실제 학습 시간 합계는 129시간 6분 32초, 검증 시간 합계는 0시간 42분 53초입니다. 진행 중 epoch는 이 합계에서 제외됩니다.
최초 시작 이후 완료까지 경과 시간은 195시간 53분 26초이며 중단·대기 시간을 포함합니다. 세부 초 단위 값은 `timing.json`에 있습니다.
첫 실행은 epoch 21까지 로그가 남았지만 중단됐고, 저장된 epoch 19에서 재개해 epoch 20·21을 다시 계산했습니다. 실제 학습 시간 합계에는 이 재계산을 포함합니다.

## 실험 조건

- 담당 J 한 건만 실행: CoSeRec `--sub_frac 0` × SASRec, 신규 1 / 기존 완료 결과 재사용 0.
- 원본 train 1,305,012행, valid/test 각각 123,876행, item_stats 89,370개. 분할과 인기도 원본 유지.
- 편집 요청/적용 65,251건 전부 삽입, 제거·치환 0건. 학습 train 1,370,263행. `budget_frac=0.05`, seed 1.
- cooccurrence cosine, 이웃 20개, history_length 가중치, adjacent timestamp. 원래 브랜치 편집 코드 사용.
- CPU, seed 1, 전체 학습 기준 최대 300 epochs, eval_step=5, stopping_step=4, 검증 NDCG@20으로 모델 선택.
- SASRec YAML 그대로: train batch 2048, eval batch 4096, export batch 512, history length 50. Top-50, 테스트 K=10/20/50.
- 공통 코드: 첨부 method/coserec의 run_backbone.py, evaluate.py, config/sasrec.yaml. 선언 커밋 `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`; ZIP에 Git 객체가 없어 커밋 신원 독립 확인은 불가하며 파일 해시를 보존했습니다.
- 고정 소스는 수정하지 않았습니다. 외부 복구 래퍼가 RecBole의 원래 resume_checkpoint와 Trainer.fit을 연결했습니다.
- 최초 체크포인트에 RNG 상태가 없어 최초 재개 난수 흐름이 중단 없는 실행과 같다고 보장할 수 없습니다. 이후 epoch 복구 파일은 RNG·로더 generator·옵티마이저·조기 종료 상태를 보존합니다.

## 가중치와 Top-50 보관 위치

실제 실행 디렉터리: `/workspace/j_coserec_sasrec/runs/coserec-5pct-SASRec-s1`. `weights.json`은 JSON 배열이고 항목 키는 backbone, checkpoint, bytes, sha256, local_path입니다.
완료 전에는 아직 Top-50에 사용한 파일이 없으므로 이 배열은 비웁니다. 진행 중 최적 가중치는 `provisional-weights.json`에 구분합니다.
완료 시 학습 로그의 실제 best-checkpoint 복원 메시지, 체크포인트 epoch·검증 점수, manifest를 대조해 `weights-verification.json`에 기록합니다.
실제 `.pth`와 `topk.csv`는 이 결과 ZIP에 넣지 않고 다음 위치에 별도 보존합니다.

- `top50_best_checkpoint`: `/workspace/downloads/session_J/SASRec-best.pth` (SHA-256 `48c8fce7f6d3ec459275f840df1f90b4048a9f30033adef057c56ffbd5ddbe72`)
- `top50`: `/workspace/downloads/session_J/SASRec-topk.csv` (SHA-256 `90d630236ad1bbccc42881eae3bc0a0ac8a5be97954b32401a84f0266c2b0d30`)

32 MiB를 넘는 다운로드 파일은 전체 파일과 20 MiB 분할본을 함께 제공합니다. 파일별 크기·SHA-256·분할 목록은 `artifacts.json`에 있습니다.
직접 다운로드 링크와 파일별 복원 명령은 [DOWNLOADS.md](DOWNLOADS.md)에 있습니다.
분할본을 같은 디렉터리에 두고 `cat 파일명.part-* > 파일명`으로 복원한 뒤 `sha256sum 파일명`을 기록된 전체 해시와 비교합니다.
압축된 Top-50은 `gzip -dc SASRec-topk.csv.gz > SASRec-topk.csv`로 복원합니다. 최종 CSV의 해시는 `topk-verification.json`에 기록합니다.

## 파일 상태와 형식 근거

- 필수 최종 결과 누락 없음

`youngmin_protocol_only.zip`의 README.md, apply_methods.py, run_experiments.py, sources.json을 프로토콜 기준으로 참고했습니다. 원본 네 파일과 SHA-256·적용 규칙은 `provenance/youngmin_protocol/` 및 `provenance/protocol-reference.json`에 보존합니다.
프로토콜의 Baby Products 데이터 건수는 이번 사용자 요청에 따라 CDS & Vinyl 원본 건수로 대체했습니다. README가 가리키는 session_D 실제 결과 디렉터리와 weights.json은 해당 ZIP에 포함되어 있지 않아, 결과 파일 구조와 JSON 배열 키는 사용자가 명시한 형식으로 맞췄습니다. 이 업로드 사본은 별도 체크아웃에서 yeji 브랜치에 게시했습니다. 실행 환경의 원본 결과와 학습 경로는 유지했습니다.
`manifests/`는 실제 manifest와 실행 설정, `logs/`는 실제 두 실행의 로그, `provenance/`는 원본 출처·복원·설정 검증 기록입니다. `data-meta.json`은 원본 meta.json의 바이트 복사본입니다.
현재 상태는 실제 프로세스 생존과 파일을 함께 확인한 스냅샷입니다. 자동 정리 감시자가 학습 중에는 epoch 단위로 갱신하고 최종 평가 성공 시 최종 ZIP·별도 파일을 생성합니다. 환경 자체가 종료되면 감시자도 중단될 수 있습니다.

## GitHub Release 배포

최적 가중치와 Top-50 압축본은 아래 Release에 보존합니다.

- [Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/session-j-cds-coserec-sasrec-seed1-20261125)
- [최적 SASRec .pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/session-j-cds-coserec-sasrec-seed1-20261125/SASRec-best.pth)
- [Top-50 CSV gzip](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/session-j-cds-coserec-sasrec-seed1-20261125/SASRec-topk.csv.gz)

실제 Top-50 복원 체크포인트는 `resumed-best.pth`, epoch 169입니다. `weights.json`의 checkpoint는 해당 파일의 Release 다운로드 URL이며 local_path는 실제 학습 파일 위치입니다.

게시 대상은 `yeji` 브랜치의 `experiments/amazon_cds_and_vinyl/results/session_J/seed_1`입니다. GitHub-facing weights.json은 영민과 동일한 다섯 키 배열이며 checkpoint에 Release 자산 URL을 기록합니다. seed 2·3은 별도 실행 중이며 이번 완료 결과에 포함하지 않습니다.
