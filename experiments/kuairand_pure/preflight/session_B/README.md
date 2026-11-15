# Pure 세션 B · 실행 전 준비

상태: **공통 Pure 실행기와 L 검증을 거친 ready lock 대기**. random_drop × BPR·LightGCN 두 run은 아직 시작하지 않았다. 기존 Baby Products 작업·결과는 변경하지 않았다.

- 호스트 `8499066c150a`, CPU 할당 한도 4 vCPU 상당, 메모리 16GiB, 점검 당시 디스크 여유 약 27GiB, GPU 없음.
- 실행 중인 학습 없음. 기존 Baby PID는 종료된 zombie 상태로 CPU를 쓰지 않는다.
- 기존 `.venv`의 Python 3.12.14 / PyTorch 2.15.0+cpu / RecBole 1.2.1을 재사용할 수 있다. [environment.txt](environment.txt)에 버전을 기록했다. 최종 실행 시 공통 lock의 환경 요구사항과 다시 대조한다.
- 공식 Pure archive 다운로드와 MD5 검증, 안전한 압축 해제, 원본 3개 CSV 필수 헤더·행 수·SHA-256 검증을 마쳤다. [preflight.json](preflight.json)에 기록했다.
- 원본은 `data/raw/kuairand_pure/` 아래에 보관하고 Git에는 올리지 않았다. 다른 머신에 자동 공유되지 않는다.
- 원본 일반 로그 1,436,609건(앞 기간 1,141,112 + 뒤 기간 295,497), 무작위 로그 1,186,059건이다. 이 값은 양성 학습 행 수가 아니다.

## random_drop 검토

기존 `src/intervene.py`의 random_drop은 seed RNG의 `choice(N, k, replace=False)`로 행 위치를 균등 비복원 추출한다. Pure에서는 공통 준비 단계에서 고정한 **원본 학습 양성 이벤트**의 N을 사용하고 `k=floor(0.05*N)`이어야 한다. raw 노출 0/1 전체에서 직접 삭제하거나, 기존 Baby 경로를 대상으로 실행하지 않는다.

샘플러·원본 행 순서·RNG 호출 순서가 달라지면 같은 seed에서도 해시가 달라지므로 세션 B에서 별도 편집 파일을 만들지 않았다. K의 SASRec과 같은 공통 random_drop 입력 SHA-256을 검증한 뒤 학습해야 한다. pruning 후 사용자 집합을 다시 만들지 않고 원래 공통 평가 대상과 빈 이력 fallback을 유지해야 한다.

## 학습 전에 필요한 것

1. A의 Pure 전용 prepare/apply_methods/run_experiments와 실제 사용 명령.
2. L의 독립 검증 근거와 `ready=true` protocol-lock.
3. lock이 고정한 실행 코드 커밋, resolved config, split·ID mapping·원본/편집 train 해시의 로컬 재현.
4. B dry-run이 random_drop BPR·LightGCN 정확히 두 개인지와 중복 큐 없음 확인.

독자적인 split·평가기·전체 학습은 만들지 않았다. 이 디렉터리는 준비 기록이며 최종 results가 아니다.

## 전체 18개 감사 인수 기준

전체 배분은 plan.json을 따른다. 현재 Pure 결과는 아직 없어 감사 결과를 PASS로 보고하지 않는다. [audit-inventory.json](audit-inventory.json)에 예상 조합 18개와 미제출 상태를 기록했다.

최종 감사는 공통 구현의 결과 스키마와 audit_results를 기준으로 실시한다. 세션별 최종 metrics·manifest·상태·로그를 확보하고, 누락/중복 0, 완료 exit 0, 동일 lock/code/config/split/ID mapping, 같은 기법의 편집 train 해시, source별 평가 event/cohort 해시와 지원 분모, 실제 예산·최적 체크포인트, 범위/유한값을 대조한다. 원본 가중치·점수를 직접 확보하지 않은 항목은 기록 기반 감사와 독립 재평가를 구분한다. 18개 모두 끝나기 전 부분 결과를 최종 감사 완료라고 표현하지 않는다.
