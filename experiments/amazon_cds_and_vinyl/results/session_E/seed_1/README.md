# CDS & Vinyl · session E · seed 1 · uniform_prune

스냅샷: 2026-11-20T03:29:52.721827+09:00 (Asia/Seoul). 완료 2/2, 진행 0/2. 과거 LightGCN 중단 시도는 별도 보존했다. 프로세스가 없는 상태를 진행 중으로 간주하지 않는다.

## 상태와 모델 선택

| backbone | 상태 | 최적 epoch (0부터 시작) | 검증 NDCG@20 | 소요 시간 |
|---|---|---:|---:|---|
| BPR | 완료 | 169 | 0.034 | 5시간 25분 54.685초 |
| LightGCN | 완료 | 234 | 0.0422 | 58시간 13분 51.149초 |

완료된 백본만 최종 테스트 결과에 포함한다. BPR은 epoch 194까지 학습한 뒤 epoch 169 가중치를 복원해 Top-50을 생성했다. LightGCN은 epoch 259까지 학습한 뒤 최적 epoch 234 가중치를 복원해 Top-50을 생성하고 최종 테스트를 완료했다. `training-status.json`은 실제 실행 큐 기록의 원본 사본이며 `process-observation.json`은 패키징 시점의 프로세스 확인 결과다.

## 최종 테스트 @20

| backbone | recall@20 | ndcg@20 | arp@20 | aplt@20 | tail_recall@20 | tail_recall_support@20 | gini@20 | coverage@20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BPR | 0.05651619361296781 | 0.02508806083021686 | 93.89846378636702 | 0.16961558332526078 | 0.014713316002310803 | 55392.0 | 0.8527746540644172 | 0.7609488642721272 |
| LightGCN | 0.07029610255416707 | 0.03185820206464644 | 98.59236736736736 | 0.11658755529723272 | 0.01895580589254766 | 55392.0 | 0.8792435444121349 | 0.6666219089179815 |

`metrics.csv`에는 완료된 백본의 K=10·20·50 전체 지표·지원 수·기존 메타데이터 열을 그대로 보관했다. 원본 CSV의 숫자 문자열을 유지했고 반올림하거나 재평가하지 않았다. Coverage·Gini·ARP·APLT와 tail 지표는 원본 `item_stats.csv`를 기준으로 한 고정 평가 코드의 출력이다.

## 실험 조건

- 담당 E: uniform_prune × BPR, LightGCN. 최초 신규 학습 2건, 첨부 기존 CDS 결과 재사용 0건. 이번 정리는 완료된 백본의 기존 결과·가중치를 사용하며 재학습·재평가하지 않는다.
- 첨부 CDS & Vinyl 원본 train 1,305,012행, valid/test 각각 123,876행, item_stats 89,370행. 분할은 `leave_last_out_given`. 원본 파일과 해시가 일치함을 재확인했다.
- seed 1, `--budget_frac 0.05`: 요청 65,251건 / 실제 제거 65,251건 / 편집 후 1,239,761행. yeji `src/interventions/uniform_prune.py`를 한 번 실행한 train을 두 백본이 공유한다.
- 공통 학습·평가: 첨부 CoSeRec `src/run_backbone.py`, `src/evaluate.py`, `config/bpr.yaml`, `config/lightgcn.yaml`. CPU, seed 1, 최대 300 epochs, `eval_step=5`, `stopping_step=4`, 검증 NDCG@20, Top-50, 최종 K=10·20·50. train batch 2048, eval batch 4096, embedding 64, learning rate 0.001. LightGCN 2 layers. CPU 스레드 4. 배치·데이터·검증 범위를 줄이지 않았다.
- 고정 커밋 선언: yeji `9a6af506111f0dec3421f71347b54ed6cbe58610`, method/coserec `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`. 첨부 ZIP에 Git 이력이 없어 커밋은 `sources.json`의 선언이며, 사용 소스의 SHA-256은 `provenance.json`에 보관했다.

## 중단·복구와 비교상의 한계

- LightGCN 시도 1: 마지막 heartbeat까지 6시간 34분 36.327초 이상. 종료 시각·원인 미확정.
- LightGCN 시도 2: 마지막 heartbeat까지 6시간 12분 32.127초 이상. 종료 시각·원인 미확정.

시도 3은 가장 진행된 호환 체크포인트(시도 1, epoch 24, 검증 0.0235)를 복원해 epoch 25부터 재개했다. 시도 2의 epoch 20~23 진행분을 최종 결과로 사용하지 않는다. 고정 소스 파일은 바꾸지 않고 `recovery/resume_backbone.py`가 동일한 고정 진입점을 실행하며 모델·옵티마이저·epoch·검증 최적값·조기 종료 상태를 복원했다. 복구 이후 매 epoch 복구 상태와 난수 상태를 원자적으로 저장했다.

**기존 체크포인트에는 난수 상태가 없다. 따라서 이번 LightGCN 복구의 확률적 학습 순서는 중단 없는 단일 실행과 완전히 같지 않다.** seed와 하이퍼파라미터는 유지했으며 이 차이는 숨기지 않고 manifest·복구 보고서에 기록했다. 최종 LightGCN 결과에도 이 복구 이력을 함께 보고한다.

시간은 `timings.json`에 초 단위로 보관했다. 완료 시간은 학습·추천 추출·최종 평가를 포함한 실행 시각 차이다. 중단 시도의 시간은 마지막 heartbeat까지의 하한으로, 환경 중단 후 대기 시간을 학습 시간에 포함하지 않는다. 원본 RecBole 로그 시각은 당시 환경의 시간대(+08:00)이며 큐 JSON의 ISO 시각은 UTC다.

## 가중치와 Top-50 보관

`weights.json`은 JSON 배열이며 기본 키는 `backbone`, `checkpoint`, `bytes`, `sha256`, `local_path`다. 완료된 Top-50을 실제 생성한 최적 `.pth`만 포함한다. 로그의 최적 가중치 복원 메시지, manifest, 실제 torch 체크포인트의 epoch·검증값·seed·backbone을 대조했다. `checkpoint-verification.json`에 증거를 보관했다.

- BPR: `/workspace/cds_uniform_e/runs/uniform_prune-5pct-BPR-s1/recbole_ckpt/BPR-Nov-16-2026_06-02-06.pth` (163,783,739 bytes, SHA-256 `6169899b6b3cb28a2cf0807e7625e4787251aa5f652851058827040e26ca9d91`).
- LightGCN: `/workspace/cds_uniform_e/runs/uniform_prune-5pct-LightGCN-s1/recbole_ckpt/LightGCN-Nov-17-2026_16-02-00.pth` (218,375,947 bytes, SHA-256 `130d79070d86fbf2d508694a0c26c80a4a633ac2028dc0eadf0ebf898bdef856`).

별도 다운로드는 `/workspace/downloads/session_E/` 아래에 있다. `downloads.json`에 실제 파일 위치·크기·SHA-256을 기록했다. 완료된 최적 가중치는 `weights/`, Top-50은 `<backbone>-topk.csv.gz`다. 원본 `.pth`와 원본 `topk.csv`도 실행 폴더에 그대로 남아 있다. 완료되지 않은 LightGCN 시도 1·2 가중치는 `interrupted-weights/`에 별도 보존하며 최종 Top-50용 가중치로 표시하지 않는다. 현재 시도의 추가 복구 상태는 `/workspace/cds_uniform_e/runs/uniform_prune-5pct-LightGCN-s1/last-training-state.pt`에 epoch 종료 후 생성된다.

파일 크기 제한 거부 없이 별도 다운로드 파일을 만들었으므로 분할하지 않았다. Top-50 복원은 `gzip -dk BPR-topk.csv.gz`이며, 복원한 CSV의 해시는 `downloads.json`의 `uncompressed_csv_sha256`과 대조한다. `.pth`는 압축하지 않은 원본 바이너리다.

## 파일 구성과 누락

- `README.md`, `metrics.csv`, `weights.json`, `manifests/`, `logs/`, `training-status.json`: 결과와 실제 실행 증거.
- `data-meta.json`: 원본 meta.json의 바이트 동일 사본. `data-sha256.json`: 원본 입력 해시·크기·행 수. `edited-train-sha256.json`: 실제 공유 편집 train 및 두 백본 입력 해시.
- `protocol/`: 첨부 `youngmin_protocol_only`의 README·실행 스크립트·sources.json. `config/`: 사용한 고정 YAML. `recovery/`: 중단·재시작·체크포인트 복구 보고서와 실행 래퍼.
- 결과 ZIP은 작은 결과 폴더만 담고 실제 `.pth`와 Top-50은 별도 다운로드로 유지한다.


- 첨부 protocol-only ZIP에는 실제 `experiments/baby_products/results/session_D/` 폴더와 weights.json 예시가 없다. 요청한 구조와 정확한 weights 키 형식을 적용했다.

## 자동 갱신·알림

LightGCN 평가가 성공하거나 실행 큐 종료를 감지하면 이 정리 스크립트를 다시 실행해 결과 폴더와 ZIP을 갱신하도록 연결했다. 환경 안의 감시는 프로세스 종료를 확인하며, 환경 전체가 중단되면 감시도 함께 멈출 수 있다. 별도의 조건 알림은 1시간 간격으로 상태·접근 가능 여부를 확인한다. 즉시 알림을 보장하지 않는다. 정상 진행 중에는 불필요한 알림을 보내지 않는다.


## GitHub Release

[seed 1 가중치와 Top-50 다운로드](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/cds-vinyl-uniform-prune-session-e-seed-1)

- BPR weights: [CDs-Vinyl-uniform_prune-seed1-BPR-best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/untagged-7129526d82b4484c9d52/CDs-Vinyl-uniform_prune-seed1-BPR-best.pth) — 163783739 bytes, SHA-256 `6169899b6b3cb28a2cf0807e7625e4787251aa5f652851058827040e26ca9d91`
- BPR top50: [CDs-Vinyl-uniform_prune-seed1-BPR-topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/untagged-7129526d82b4484c9d52/CDs-Vinyl-uniform_prune-seed1-BPR-topk.csv.gz) — 49750822 bytes, SHA-256 `85ce47c471c7e225375f54a2f96a13a1050e3f22c2392d853411317911f07c85`
- LightGCN weights: [CDs-Vinyl-uniform_prune-seed1-LightGCN-best.pth](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/untagged-7129526d82b4484c9d52/CDs-Vinyl-uniform_prune-seed1-LightGCN-best.pth) — 218375947 bytes, SHA-256 `130d79070d86fbf2d508694a0c26c80a4a633ac2028dc0eadf0ebf898bdef856`
- LightGCN top50: [CDs-Vinyl-uniform_prune-seed1-LightGCN-topk.csv.gz](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/download/untagged-7129526d82b4484c9d52/CDs-Vinyl-uniform_prune-seed1-LightGCN-topk.csv.gz) — 49926286 bytes, SHA-256 `2c6223b5f9050e675391f5d772ab931063d4cbfc01ac3634e8c7df530beca6c2`

weights.json은 원래 다섯 키를 유지하며 release_asset_url과 topk_asset_url에 실제 Release URL을 추가했다. local_path는 실험 환경의 원본 경로이다. 이 폴더는 seed 1의 두 최종 결과만 포함한다.
