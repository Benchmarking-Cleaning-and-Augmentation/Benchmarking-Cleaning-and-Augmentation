# Pure 세션 L · 확장 실행 · baseline × SASRec (seed 2)

> **이 결과는 protocol-lock 밖의 확장 실행이다.** pure-v1과 lock은 seed 1만 허용한다. 이 run은 lock이 고정한 코드·입력·설정을 그대로 쓰고 학습 seed만 2로 바꿨다. 18개 run 집계(`results/session_*`)에 넣지 않으며 A의 `audit_results.py` 대상도 아니다. 확장 실행기(`extension_L/run_seed.py`)와 이어서 하기 학습(`extension_L/resume_fit.py`)은 L이 만들었고, 잠긴 파일이 아니라서 L의 독립 검증 리뷰가 덮지 않는다. 대신 이 run의 산출물은 [final_run_review.json](final_run_review.json)으로 따로 재검증했다.

학습, 최적 체크포인트 복원, 세 소스의 노출 점수 export, 두 소스 평가, top-50과 인기 지표까지 끝났다(`state=completed`, exit 0). seed 2 하나의 결과이며 통계적 유의성을 주장하지 않는다.

## 결과

최적 epoch **60**(검증 GAUC 0.592488), 총 85 epoch에서 비개선 검증이 5회 연속이라 조기 종료했다. 전체 소요 10.1시간, 최대 RSS 3.3GiB.

### 노출 반응 예측 (warm 평가 집합)

| 소스 | pooled AUC | 사용자 가중 AUC (GAUC) | macro 사용자 AUC | 이벤트 | AUC 지원 사용자 / 이벤트 |
|---|---:|---:|---:|---:|---:|
| 검증(일반) | 0.6057 | 0.5925 | 0.5922 | 81,957 | 9,743 / 64,141 |
| 테스트(일반 노출) | 0.5977 | 0.5818 | 0.5840 | 270,957 | 18,940 / 257,169 |
| 테스트(무작위 노출) | 0.5996 | 0.6284 | 0.6293 | 1,001,763 | 19,800 / 935,934 |

평가 집합(이벤트·사용자·AUC 지원 수)은 seed 1과 같다. 모델 선택은 검증 GAUC다.

### 노출 후보 안 순위

| 소스 | K | Recall | NDCG | 지원 사용자 |
|---|---:|---:|---:|---:|
| 일반 테스트 | 10 | 0.8366 | 0.7365 | 20,967 |
| 일반 테스트 | 20 | 0.9609 | 0.7850 | 20,967 |
| 일반 테스트 | 50 | 0.9982 | 0.8020 | 20,967 |
| 무작위 테스트 | 10 | 0.5706 | 0.4835 | 19,806 |
| 무작위 테스트 | 20 | 0.7617 | 0.5441 | 19,806 |
| 무작위 테스트 | 50 | 0.9155 | 0.5986 | 19,806 |

### 전체 vocabulary top-50 (공통 사용자 23,655명, 7,083개 아이템)

| K | ARP | APLT | Gini | Coverage |
|---:|---:|---:|---:|---:|
| 10 | 845.4 | 0.0917 | 0.9285 | 0.5286 |
| 20 | 789.7 | 0.0984 | 0.9159 | 0.6160 |
| 50 | 680.8 | 0.1201 | 0.8901 | 0.7343 |

## 출처와 재현

- 기준 lock: `ready=true`, 코드 서명 `830b9649fff3aa75baf3728c1761c448e26a0818978efd13b30b428e0fce7a8e`, 입력 서명 `b7b1778dfd2c5e4c1411184af792dd1f6f41ca994a980ef1f5235f3e120f6875`, 실행 코드 커밋 `86fe0d8f`. 이 run은 같은 lock을 `protocol_lock.verify`로 확인한 뒤 시작했다(`lock_sha256` 4e48c34271ac…).
- 학습 설정: [baseline-SASRec-s2.resolved_config.json](baseline-SASRec-s2.resolved_config.json). seed 외에는 seed 1과 같다.
- 하드웨어: CPU 4코어, 메모리 15GiB, GPU 없음, 할당기 jemalloc. 상세는 [environment.json](environment.json).
- 이 seed의 첫 시도는 컨테이너 재부팅으로 epoch 76에서 끊겼다([attempt1-interrupted.md](attempt1-interrupted.md)). 이어서 하기를 넣은 뒤 처음부터 다시 했고, 겹치는 검증 epoch 15개(5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75)의 손실과 검증 GAUC는 소수점 끝자리까지 모두 같다.
- 이 시도는 중단 없이 끝났고 이어서 하기는 쓰이지 않았다.
- 독립 재검증 [final_run_review.json](final_run_review.json) 19/19: 점수 export로 scikit-learn AUC를 다시 계산(1e-9 이내), 새 프로세스에서 `best.pth`를 복원해 검증 점수가 비트 단위로 같고, top-50에서 인기 지표를 다시 계산해 일치한다.

## 한계

seed 1과 같다(불완전한 시청 이력, warm 평가 집합, 일반·무작위 노출 비교를 인과로 읽지 않음). 자세한 수치는 [verification/session_L/README.md](../../verification/session_L/README.md).

## 가중치

체크포인트와 점수·top-50 export는 컨테이너 runtime에만 있고 **업로드하지 않았다**(`not_uploaded`). 크기와 SHA-256은 [weights.json](weights.json)에 있다.
