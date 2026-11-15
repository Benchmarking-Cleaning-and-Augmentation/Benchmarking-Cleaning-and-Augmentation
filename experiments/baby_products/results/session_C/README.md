# Session C · Baby Products random_add × BPR, LightGCN 최종 결과

이 세션은 random_add의 BPR·LightGCN 두 run을 맡았습니다. random_add × SASRec은 세션 I로 넘겼습니다. 두 run 모두 아래 단계를 끝까지 성공했고 종료 코드는 0입니다. 실패 로그는 없습니다.

- 학습 (조기 종료)
- 최적 체크포인트 복원
- 사용자 150,777명의 top-50 추천 생성 (각 7,538,850행)
- K=10/20/50 평가

## 테스트 지표

| 백본 | 최적 epoch (valid NDCG@20) | 조기 종료 | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | Recall@50 | NDCG@50 | Coverage@20 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| BPR | 9 (0.0152) | epoch 34 | 0.0196 | 0.0096 | 0.0323 | 0.0128 | 0.0623 | 0.0187 | 0.216 |
| LightGCN | 44 (0.0183) | epoch 69 | 0.0211 | 0.0111 | 0.0341 | 0.0144 | 0.0621 | 0.0199 | 0.409 |

반올림하지 않은 전체 지표(ARP, APLT, Gini, tail recall 포함)는 [metrics.csv](metrics.csv)에 있습니다.

## 검증 경과 (valid NDCG@20)

- BPR: 0.0141(4) → **0.0152(9)** → 0.0151 → 0.0149 → 0.0146 → 0.0140 → 0.0140(34) 종료
- LightGCN: 0.0145(4) → 0.0153 → 0.0153 → 0.0156 → 0.0159 → 0.0167 → 0.0177 → 0.0179 → **0.0183(44)** → 0.0181 → 0.0179 → 0.0175 → 0.0172 → 0.0167(69) 종료

## 데이터·학습 조건과 출처

- **데이터:** 공식 5-core leave-last-out 분할. 사용자 150,777, 상품 36,013, train 939,529, valid/test 각 150,777. [data-sha256.json](data-sha256.json)의 해시가 세션 I·F와 같음을 확인했습니다.
- **random_add 편집:** 46,976건(5%), 편집 후 train 986,505, seed 1. [edited-train-sha256.json](edited-train-sha256.json)
- **학습 설정:** 최대 300 epochs, eval_step=5, stopping_step=4, valid NDCG@20 기준 선택, 전체 상품 대상 평가, 동결된 BPR/LightGCN config 그대로.
- **실행 커밋:** 큐 시작 `youngmin` `19d64558d54d456e1ef197abbc369e98c22c2f31`. 학습 코드는 `method/coserec` `9cf11dda8828b9aabf1a92ebcd8284789b05da2e`.
- **환경:** Intel Xeon 2.30GHz vCPU 4개(클라우드 VM), 메모리 15GiB, GPU 없음(`--device cpu`, 스레드 4). Python 3.12, PyTorch 2.15.0(PyPI, CUDA 미사용), RecBole 1.2.1, pandas 3.1.1, numpy 2.5.4.
- **시간:** BPR 08:01–08:30 UTC(epoch당 약 18초, 검증 약 150초). LightGCN 08:31–15:49 UTC(epoch당 약 330초, 검증 약 155초). 2026-11-14.

## 실행 기록

1. 재배분 전 가이드로 B 큐(random_add+repeat_add)를 07:54에 시작했다가 epoch 1 도중 멈췄습니다. 같은 조건의 random_add BPR이 처음부터 다시 학습됐고, `logs/random_add-5pct-BPR-s1.log` 앞부분(07:54–08:01)이 그 시도입니다. 이때 생긴 `BPR-Nov-14-2026_07-54-55.pth`는 평가한 모델이 아닙니다.
2. 08:01에 `--shard C`(당시 random_add × 3)로 다시 시작했습니다.
3. SASRec을 세션 I로 넘기려고 11:32에 큐 부모 프로세스만 멈췄습니다. LightGCN 학습 프로세스는 그대로 계속했고, 학습이 끝난 뒤 [logs/finish_lightgcn.py](logs/finish_lightgcn.py)가 큐와 같은 인자로 `evaluate.py`를 실행하고 상태 파일을 갱신했습니다.

## 가중치·top-50 보관 (Git 분할 파일)

Release 업로드 토큰 없이 [archives/](archives/)에 45 MiB 단위로 나눠 커밋했습니다. 패키지는 [WEIGHTS_HANDOFF.md](../../WEIGHTS_HANDOFF.md)의 기법-모델 이름 규칙을 따르며, 가중치 1개, train/valid/test·item_stats·meta·train_edited, 동결 소스·config, 패키지 버전, 지표·로그, 파일별 `MANIFEST.sha256`을 담습니다. top-50 CSV는 패키지와 별도로 xz 압축해 두었습니다. 크기와 해시는 [archive.json](archive.json), [weights.json](weights.json)에 있습니다.

```bash
cd experiments/baby_products/results/session_C/archives
sha256sum -c parts.sha256 topk.csv.xz.sha256
cat random-add-bpr.tar.gz.part* > random-add-bpr.tar.gz
cat random-add-lightgcn.tar.gz.part* > random-add-lightgcn.tar.gz
sha256sum -c random-add-bpr.tar.gz.sha256 random-add-lightgcn.tar.gz.sha256
tar -xzf random-add-bpr.tar.gz && tar -xzf random-add-lightgcn.tar.gz
xz -dk random_add-5pct-BPR-s1.topk.csv.xz random_add-5pct-LightGCN-s1.topk.csv.xz
```

조각을 합친 결과와 xz 해제 결과가 원본 SHA-256과 같음을 커밋 전에 확인했습니다.
