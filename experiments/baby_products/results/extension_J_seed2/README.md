# Baby Products · coserec(증강만) × SASRec · seed 2 (세션 J 추가 seed)

**잠긴 18회 감사(seed 1) 밖의 추가 seed 실험**입니다. seed 1은 `../session_J/`에 있고, seed 3은 다른 세션이 맡습니다.

## 성공 여부 (각각 따로)

| 단계 | 결과 |
|---|---|
| 학습 | 성공. 40 epoch, 최적 epoch 14, valid NDCG@20 0.0267. 최적 이후 검증 5번 연속 개선 없음으로 조기 종료 |
| 추천(score) 생성 | 성공. 150,777명 × top-50 (`topk.csv` sha256 `938ca2ed…`, 가중치·추천 파일은 커밋하지 않음) |
| 평가 | 성공. K=10/20/50, 사용자 150,777명 전원 평가 |

로그에 `COMPLETED coserec-5pct-SASRec-s2`가 있고 종료 코드는 0입니다. 마지막 시도(attempt 4)는 2026-11-20 05:32:49Z에 시작해 16:36:53Z에 끝났습니다(학습 약 10.9시간).

## 테스트 지표 @20

Recall 0.059107 · NDCG 0.026829 · ARP 807.7623 · Gini 0.967839 · Coverage 0.575848 · Tail recall 0.006856

전체 K=10/20/50 지표는 `coserec-5pct-SASRec-s2.metrics.csv`에 있습니다. 검증 NDCG@20은 epoch 4/9/14/19/24/29/34/39에서 0.0245/0.0267/0.0267/0.0263/0.0265/0.0263/0.0264/0.0261입니다.

## 편집 조건

- 증강만(insert) 적용: `operator=insert`, `sub_frac=0.0`, `n_edits_actual = budget_requested = 46,976`, train 939,529 → 986,505. 확인은 학습 전 `apply_methods.py`와 체인 스크립트에서 단언으로 했습니다.
- 편집 train SHA-256: `7ccd6b22a60e8c49bb734be5367c505c5a8037b2f3b1b4c01772809109771218` (seed 1의 `b764aac9…`와 다른 편집본이 정상입니다).
- **seed 규약:** 추가 seed는 편집 seed(`apply_methods.py --seed 2`)와 백본 seed를 같이 바꿨습니다. 입력 데이터(train/valid/test)는 seed 1과 같습니다.

## 환경과 재시작 기록

- CPU 4코어(Intel Xeon 2.10GHz), GPU 없음. **PyTorch 2.15.0+cpu 빌드**, RecBole 1.2.1, Python 3.12, jemalloc(`LD_PRELOAD`)로 속도만 영향. seed 1은 다른 PyTorch 빌드(PyPI 2.15.0)에서 돌았습니다.
- 러너 커밋 `ebd8553`(브랜치 `claude/modest-hawking-dls2tc`), 학습 코드는 `method/coserec` 커밋 `9cf11dda…`.
- 학습은 재개되지 않아 컨테이너가 재시작될 때마다 처음부터 다시 했습니다. attempt 1–3이 각각 epoch 10, 17, 0에서 재시작으로 끝났고 로그는 `attempts/`에 보존했습니다. `coserec-5pct-SASRec-s2.log.txt`는 4번의 시도가 이어 붙은 원본이라 앞부분 valid 값이 섞여 있습니다. 최종 결과는 마지막 시도(attempt 4)만의 값이며 `status.json`에 정리했습니다.
- 가중치는 업로드하지 않았습니다(`weights: not_uploaded`).
