# Pure 세션 F · 실행 전 준비

상태: **L 독립 검증과 `ready=true` protocol-lock 대기.** 담당은 coserec(insert-only) × BPR·LightGCN 두 run이고 **학습은 시작하지 않았다.** `reviews/session_L.json`이 없고 lock은 `ready=false`다. 기존 Baby Products 작업과 결과는 변경하지 않았다.

## 환경

- 독립 클라우드 컨테이너, CPU 4코어(Intel Xeon 2.30GHz), 메모리 15GiB, 디스크 여유 약 17GiB, GPU 없음. 실행 중인 학습 프로세스 없음. 상세는 [environment.txt](environment.txt).
- 이 컨테이너는 Baby Products shard F를 실행한 곳이다. Baby 큐는 모두 끝났고 `runs/baby_products/`와 `.venv`는 건드리지 않았다. Pure 산출물은 `data/raw/kuairand_pure/`, `runs/kuairand_pure/`에만 쓴다.
- lock은 `torch==2.15.0+cpu`를 요구한다. 기존 `.venv`의 torch는 `2.15.0`(CUDA 빌드, GPU 없음)이라 패키지 비교가 어긋난다(세션 J가 먼저 지적). 이 머신에서는 `download.pytorch.org`가 열려 있어서 **별도 venv `runs/kuairand_pure/venv-pure`에 `torch==2.15.0+cpu`와 lock의 다른 패키지 버전을 그대로 설치**했다. 그 venv에서 패키지 비교가 lock과 같다. 설치한 venv는 Git에 올리지 않았다. CUDA 빌드와 `+cpu` 빌드가 CPU에서 비트 단위로 같은 결과를 내는지는 확인하지 않았다.

## 다운로드와 재현

- 공식 archive를 받아 MD5(`0820331067a3784d9691136f772b35a7`)와 gzip 무결성을 확인했다. archive와 원본 3개 로그의 SHA-256은 세션 B·J의 기록과 같다([preflight.json](preflight.json)).
- 공통 `prepare.py`, `apply_methods.py`를 그대로 실행했다. 개인별 분할이나 평가기는 만들지 않았다.
- 코드 파일 해시, 입력(데이터·편집) 해시, `code_signature`, `inputs_signature`가 모두 커밋된 lock과 같다. 6종 편집의 `edited_sha256`도 lock과 모두 같다. pure venv에서는 패키지 해시도 같다.
- A의 `checks` 19개를 pure venv에서 다시 실행해 통과했다. `--shard F --dry-run`은 coserec BPR, coserec LightGCN 정확히 2개이고 `training_started=false`다. `--shard all`은 거부되고 `protocol_lock.py verify`는 `ready=false`를 이유로 거부한다.

## coserec 편집 검토

[coserec_edit_check.py](coserec_edit_check.py)(읽기 전용)의 결과가 [coserec-edit-check.json](coserec-edit-check.json)이다. 편집 train 해시는 `407fefd66947261367216719fa3c1039f6bd1e20af04094cc1f0252a391f01d5`로 lock 및 세션 J의 재현과 같다. 같은 공통 산출물을 쓰므로 F와 J의 해시가 일치한다.

| 항목 | 값 |
|---|---:|
| 편집 전 학습 양성 N (공통 eligible 사용자) | 488,927 |
| 예산 floor(0.05 N) | 24,446 |
| 추가 / 삭제 | 24,446 / 0 |
| 편집 후 이벤트 | 513,373 |
| manifest | `insert-only`, `sub_frac=0`, top_n 20, history_length 가중, adjacent |
| 원본 이벤트 변경 | 없음(모두 동일) |
| 추가 이벤트의 라벨 | 1만 |
| 추가 쌍 중 기존 양성 쌍 / 학습 기간 `is_click=0` 쌍 | 0 / 0 |
| eligible 밖 사용자 / 어휘 밖 아이템 | 0 / 0 |
| 학습 기간 사용자 시간 범위 밖 타임스탬프 | 0 |
| 삽입을 받은 사용자 / 사용자당 최대 | 13,018 / 12 |
| 삽입 아이템 종류 | 4,928 |
| 편집 후 빈 이력 사용자 | 0 |

- 삽입 수와 사용자 이력 길이의 상관은 0.61이라 history_length 가중이 반영된다.
- 이전 점검(세션 J)에서 금지 쌍 없이 돌리면 예산의 약 8.0%가 이미 `is_click=0`으로 관측된 쌍에 들어갔다. 공통 어댑터는 train의 `is_click=0` 쌍을 제외하며 그 수는 0이다.
- 감사용으로 센 값: 추가된 쌍 중 valid 248건, standard test 691건, random test 148건이 평가 파일에도 나타난다. 편집을 확정한 뒤에 센 수치이고 후보 제외·라벨 변경에는 쓰지 않았다(PROTOCOL §4). 합성 양성이 평가 노출과 우연히 겹치는 정도로 해석하고 정답을 읽은 누출로 보지 않는다.

## 예상 비용 (A의 2 epoch smoke 기준, 참고용)

BPR 약 1.9초/epoch, LightGCN 약 34.8초/epoch, 검증 약 5초, 프로세스 최대 메모리 약 1.15GiB. Baby Products보다 훨씬 가볍지만 실제 epoch 수는 GAUC 개선에 달려 있다.

## 학습 전에 남은 것

1. L의 `reviews/session_L.json`(독립 검증 통과, 코드·입력 서명 일치)과 A의 `ready=true` lock 발행.
2. 발행된 lock의 코드 커밋, 입력·편집 해시, 패키지 버전을 다시 확인한다. 코드나 입력 서명이 바뀌면 이 기록의 재현 결과는 무효이고 새 서명으로 다시 확인한다. lock이 이 머신의 패키지(`torch==2.15.0+cpu`)와 맞는지도 다시 확인한다.
3. `--shard F --dry-run`이 2개인지 확인하고 같은 머신에서 다른 큐가 돌지 않을 때만 `run_experiments.py --shard F --device cpu`를 한 번 실행한다. 이때는 `runs/kuairand_pure/venv-pure`의 python을 쓴다.
