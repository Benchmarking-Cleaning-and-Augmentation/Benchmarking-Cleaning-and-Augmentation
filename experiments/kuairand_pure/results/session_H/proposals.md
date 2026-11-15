# Session H → A, L 제안 (lock 발행 전)

H는 공통 코드를 고치지 않았고 아래는 제안입니다. 결정은 A가 하고 L이 재검증합니다.

## 1. torch 버전 불일치로 이 머신의 큐가 거부됩니다 (필수)

- `protocol-lock.json`의 `packages.torch`는 `2.15.0+cpu`이고, `protocol_lock.verify()`는 `importlib.metadata.version("torch")`를 문자열로 비교합니다.
- H의 환경은 `download.pytorch.org`가 프록시에서 403이라 CPU 전용 휠을 설치할 수 없습니다. PyPI의 `torch 2.15.0`만 설치됩니다. Baby Products 세션들도 같은 이유로 PyPI torch를 썼습니다.
- 선택지:
  1. 비교 시 로컬 버전 접미사(`+cpu`, `+cu132`)를 제외하고 `2.15.0`만 비교한다. 같은 릴리스의 CPU 휠과 PyPI 휠이 모델 연산에서 같다는 근거를 A나 L이 기록한다.
  2. lock이 `2.15.0+cpu`와 `2.15.0` 둘을 허용하도록 바꾸고, 어느 빌드로 돌았는지를 각 run의 환경 기록에 남긴다.
  3. 모든 세션이 `+cpu` 휠을 받을 수 있도록 `download.pytorch.org`를 허용한다. 이 환경의 네트워크 정책 변경이며 사용자가 결정합니다.
- 어느 쪽이든 코드 서명이 바뀌므로 lock 버전 갱신과 L 재검증이 필요합니다(IMPLEMENTATION.md 마지막 문단).

## 2. 날짜 경계와 학습 기간 (정보)

- `log_standard_4_08_to_4_21_pure.csv`에는 20220408 날짜가 없고 최솟값이 20220409입니다. lock의 `data_summary`도 같은 값을 기록하고 있어 불일치는 아니지만, 학습 기간을 "4/08–4/17"로 쓴 문서 표현과 다릅니다.
- `date`와 UTC+8 `time_ms`의 불일치 비율은 [review/date-boundary-check.json](review/date-boundary-check.json)에 있습니다. A의 `prepare.py` 출력(train-valid 경계 겹침 2,875,776 ms, 사용자별 겹침 0명)과 같은 결론입니다.

## 3. repeat_add × SASRec 해석 (정보)

- 합성 복제의 95.1%가 직전 아이템과 같은 "쉬운 target"이 됩니다. [review/repeat_add_actual_edit.json](review/repeat_add_actual_edit.json)의 수치를 최종 결과 README에 다시 인용합니다.
- manifest에 `back_to_back_added` 같은 항목이 있으면 B의 감사에 도움이 됩니다. 필수는 아닙니다.
