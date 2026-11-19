# Pure 세션 L · baseline × SASRec (seed 1) 최종 결과

학습, 최적 체크포인트 복원, 세 소스의 노출 점수 export, 두 소스 평가, 전체 vocabulary top-50과 인기 지표까지 모두 끝났다(`state=completed`, exit 0, `training_completed`·`evaluation_completed` 참). 담당은 baseline × SASRec 한 건이고 다른 모델·기법은 실행하지 않았다. 이 결과는 seed 1 하나이며 통계적 유의성을 주장하지 않는다.

## 결과

최적 epoch **35**(검증 GAUC 0.590725), 총 60 epoch에서 비개선 검증이 5회 연속이라 조기 종료했다. 전체 소요 7.9시간(데이터 로딩·학습·검증·평가 포함), 최대 RSS 3.3GiB.

### 노출 반응 예측 (warm 평가 집합)

| 소스 | pooled AUC | 사용자 가중 AUC (GAUC) | macro 사용자 AUC | 이벤트 | AUC 지원 사용자 / 이벤트 |
|---|---:|---:|---:|---:|---:|
| 검증(일반) | 0.6060 | 0.5907 | 0.5901 | 81,957 | 9,743 / 64,141 |
| 테스트(일반 노출) | 0.5982 | 0.5808 | 0.5820 | 270,957 | 18,940 / 257,169 |
| 테스트(무작위 노출) | 0.5994 | 0.6295 | 0.6302 | 1,001,763 | 19,800 / 935,934 |

모델 선택은 검증 GAUC(사용자 가중 AUC)다. 테스트 소스를 조기 종료·선택에 쓰지 않았다. 일반 노출과 무작위 노출은 사용자·시점·양성률(약 45% / 약 18%)이 달라 성능 차이를 인과 효과로 읽지 않는다.

### 노출 후보 안 순위 (unique 노출 아이템, any-positive, train seen mask 없음)

| 소스 | K | Recall | NDCG | 지원 사용자 |
|---|---:|---:|---:|---:|
| 일반 테스트 | 10 | 0.8369 | 0.7354 | 20,967 |
| 일반 테스트 | 20 | 0.9610 | 0.7836 | 20,967 |
| 일반 테스트 | 50 | 0.9982 | 0.8006 | 20,967 |
| 무작위 테스트 | 10 | 0.5703 | 0.4832 | 19,806 |
| 무작위 테스트 | 20 | 0.7619 | 0.5442 | 19,806 |
| 무작위 테스트 | 50 | 0.9155 | 0.5987 | 19,806 |

후보 집합이 작아서 Recall@50이 1에 가깝다. 전체 상품 검색 성능이 아니다.

### 전체 vocabulary top-50 (공통 사용자 23,655명, 7,083개 아이템)

| K | ARP | APLT | Gini | Coverage |
|---:|---:|---:|---:|---:|
| 10 | 889.1 | 0.0774 | 0.9390 | 0.4394 |
| 20 | 809.2 | 0.0895 | 0.9246 | 0.5265 |
| 50 | 679.3 | 0.1163 | 0.8963 | 0.6507 |

인기도·head는 편집 전 학습 양성 이벤트 빈도 기준이다(head=상위 20%=1,417개). 관측되지 않은 쌍을 음성으로 채운 정확도가 아니므로 ARP/Gini 변화를 선호 예측 개선으로 해석하지 않는다.

## 출처와 재현

- lock: `ready=true`, 코드 서명 `830b9649fff3aa75baf3728c1761c448e26a0818978efd13b30b428e0fce7a8e`, 입력 서명 `b7b1778dfd2c5e4c1411184af792dd1f6f41ca994a980ef1f5235f3e120f6875`, 실행 코드 커밋 `86fe0d8f`. 리뷰는 L(`reviews/session_L.json`)이 했고 A가 발행했다. run 매니페스트의 `lock_sha256`이 이 lock과 같다.
- 하드웨어: CPU 4코어(cgroup v1이라 `cpu_max`는 `unavailable`), 메모리 15GiB, GPU 없음, `--device cpu`. 할당기 jemalloc(`LD_PRELOAD`, `MALLOC_CONF=oversize_threshold:0,background_thread:true,dirty_decay_ms:-1,muzzy_decay_ms:-1`). 패키지: torch 2.15.0+cpu, recbole 1.2.1, numpy 2.5.4, pandas 3.1.1, scipy 1.18.1. 상세는 [environment.json](environment.json).
- **세 번째 시도의 결과다.** 컨테이너가 두 번 중단되어 앞선 두 시도가 끊겼다([attempt1](attempt1-interrupted.md), [attempt2](attempt2-interrupted.md)). 학습 코드에 이어서 하기가 없어 처음부터 다시 했다. 세 시도는 서로 다른 컨테이너에서 돌았고, 겹치는 모든 epoch(5, 10, 15, 20, 25)의 학습 손실과 검증 GAUC가 소수점 끝자리까지 같다.
- 독립 재검증: [final_run_review.json](final_run_review.json) 19/19. 점수 export로 scikit-learn AUC를 다시 계산(1e-9 이내), 새 프로세스에서 `best.pth`를 복원하면 검증 점수 81,957개가 비트 단위로 같고, top-50에서 인기 지표를 다시 계산해 일치한다. A의 `audit_results.audit()`을 이 run만 담은 폴더에 적용하면 오류가 없다.

## 한계

- Pure는 후보 풀 밖의 시청을 제거한 불완전한 시청 이력이다. SASRec 이력은 학습 기간(4/9–4/17)의 마지막 50개 양성이며 중앙값 15개다. 자세한 수치는 [verification/session_L/README.md](../../verification/session_L/README.md).
- 평가는 warm 사용자·아이템에 한한다. 검증 4.6%, 일반 테스트 8.3%, 무작위 테스트 15.5%의 원본 이벤트가 분모에서 빠진다.
- 이 run의 pooled AUC와 tab별 AUC는 L이 고친 float64 계산(`86fe0d8`)으로 만들었다.

## 가중치

체크포인트(2,240,057바이트, 약 2.1MiB)와 점수·top-50 export는 컨테이너 runtime에만 있고 **업로드하지 않았다**(`not_uploaded`). 크기와 SHA-256은 [weights.json](weights.json)에 있다. 컨테이너가 회수되면 사라진다.
