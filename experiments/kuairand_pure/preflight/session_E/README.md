# Pure 세션 E · 사전 점검 (uniform_prune × BPR·LightGCN)

**학습은 시작하지 않았다.** 두 run(`uniform_prune-BPR-s1`, `uniform_prune-LightGCN-s1`) 모두 `not_started`이다. 이 디렉터리는 사전 점검이며 최종 결과가 아니다. 최종 결과는 lock 발행 후 `results/session_E/`에 올린다.

## 학습을 막고 있는 것

1. **protocol-lock `ready=false`**, `reviews/session_L.json` 없음(L의 독립 검증 대기). PROTOCOL §7에 따라 그 전에는 전체 학습을 하지 않는다.
2. **torch 빌드 불일치.** lock의 packages는 `torch 2.15.0+cpu`를 정확히 요구하고, `protocol_lock.verify`는 버전 문자열을 그대로 비교한다. 이 머신은 PyPI의 `torch 2.15.0`(local tag 없음)만 설치할 수 있다. CPU 휠 호스트 `download-r2.pytorch.org`가 프록시에서 HTTP 403이다. 이 상태로는 lock이 `ready=true`가 되어도 `verify`가 `lock packages mismatch`로 실행을 거부한다.
   - 해결 후보: (a) 환경의 네트워크 허용 목록에 `download-r2.pytorch.org` 추가, (b) A가 lock의 torch 비교를 local tag를 제외한 `2.15.0`으로 완화하고 L이 재검증. 공통 코드 변경이므로 A의 결정이며 E에서는 코드를 바꾸지 않았다.

## 독립 재현한 것

- 데이터: Zenodo 아카이브 MD5 `0820331067a3784d9691136f772b35a7` 일치, gzip/tar 정상. 원본 CSV 3개 SHA-256이 lock과 일치([raw-sha256.json](raw-sha256.json)).
- A의 `prepare.py`, `apply_methods.py`를 그대로 실행해 **lock의 코드·입력·서명이 모두 일치**함을 확인했다(code_signature, inputs_signature). 편집 6종 train 해시도 lock과 같다. 패키지만 위 이유로 불일치.
- `validate_data.py` 통과(편집 해시는 미래 감사 후에도 불변), Pure 검사 19개 통과. `run_experiments.py --shard E --dry-run`은 `uniform_prune BPR`, `uniform_prune LightGCN` 2개만 출력한다.
- 환경: CPU 4코어(Xeon 2.1GHz), RAM 15GiB, GPU 없음, 기존 학습 프로세스 없음. Baby Products 산출물(`runs/baby_products`, `data/amazon_baby_products`)은 건드리지 않았고 Pure는 `runs/kuairand_pure/pure-v1`을 쓴다.

## uniform_prune 검토

- 편집 전 eligible 양성 이벤트 N=488,927, 예산 `floor(0.05N)`=24,446. 삭제 24,446, 추가 0, 편집 후 이벤트 464,481·unique pair 459,591·활성 아이템 7,057(vocabulary는 항상 7,083).
- **random_drop과 같은 균등 삭제 분포의 다른 구현이다.** uniform_prune은 `rng.permutation(n)[:budget]`, random_drop은 `rng.choice(n, budget, replace=False)`로 같은 분포(균등 비복원)에서 서로 다른 표본을 뽑는다(편집 train 해시 `bafb4e0c…` ≠ `e8fdce98…`). 두 기법의 차이를 서로 다른 정제 원리의 효과로 해석하지 않는다. 차이는 표본 변동과 구현 차이로 본다.
- 삭제 후 train 이력이 0건이 된 eligible 사용자는 2명(random_drop은 3명)이다. 이들의 평가 이벤트는 분모에서 빠지지 않으며 모든 아이템 점수 0, 순위 동점은 item_id 오름차순이다.
- 편집은 train-only 입력만 읽고, `is_click=0` 노출을 양성으로 만들지 않는다. 삭제 방식이라 금지 쌍·미래 이벤트와 무관하다.

## 시간 경계 메모

원본 `date`가 기준이며 `time_ms`와 달력이 약 0.8%(9,210/1,141,112행, 대부분 23시대) 어긋난다. 학습/검증 경계에서 `time_ms`가 겹치는 이벤트가 있다(train 쪽 1,335건이 valid 최소 시각보다 늦음). PROTOCOL r1대로 date 기준으로 분할하고 이 사실을 보고한다.
