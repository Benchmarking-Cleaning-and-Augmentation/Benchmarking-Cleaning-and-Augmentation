# A 실데이터 smoke · 최종 학습 결과 아님

baseline BPR/LightGCN을 각각 2 epoch 순차 실행했고, 두 모델 모두 최적 checkpoint 복원, standard_valid/standard_test/random_test 노출 점수 export, 노출 평가와 full-vocabulary top50 평가까지 완료했다. 최종 300-epoch/early-stop 실행과 별도인 `runs/kuairand_pure/pure-v1/smoke/` 산출물이다. 최종 18회 집계에 포함하지 않는다.

| 모델 | 학습 초/epoch (2회 평균) | GAUC 검증 초/회 | 준비·학습·전체 평가 총 시간 | 프로세스 최대 RSS |
|---|---:|---:|---:|---:|
| BPR | 1.86 | 4.77 | 49.1초 | 1.06GiB |
| LightGCN | 34.84 | 4.97 | 112.7초 | 1.15GiB |

일반 테스트 점수 저장·평가 약 2.5초, 무작위 테스트 약 9.2초, 전체 vocabulary top50 생성·저장·인기 평가 약 12.4–14.3초다. 이 시간은 gzip CSV 저장을 포함하며 하드웨어·동시 부하에 따라 변한다. RSS는 동일 순차 큐 프로세스의 누적 최고값이다. 메모리·배치·epoch 프로토콜을 바꾸지 않았다.

실행 모델 코드: `7776fa2cb14ca283d0a64aff2f4584167eeef455`. 이후 `667d3ea279b38846071ab8b92ddd0b2d290ef905`는 지표 CSV의 provenance 열만 추가했다. 저장한 지표의 값·가중치·점수·학습 결과는 바꾸지 않았고 같은 값에 해당 메타데이터 열을 붙여 다시 내보냈다. 각 manifest에 실제 실행 소스 해시와 metadata export 커밋을 구분해 보존했다.

첫 LightGCN 시도의 SciPy sparse float64/float32 불일치는 고쳐서 위 두 epoch smoke를 다시 완료했다. `preliminary-LightGCN-dtype-failure.log.txt`는 초기 실패 기록이며 최종 상태와 혼동하지 않는다. BPR/LightGCN의 최종 `exit_code=0`, `training_completed=true`, `evaluation_completed=true`는 manifest에 기록했다.

원본 데이터·가중치·노출 점수·top50 원본은 runtime에 보존하고 일반 Git에는 올리지 않는다. 체크포인트 상태는 `not_uploaded`이며 이 머신 경로는 공유 다운로드 링크가 아니다.

L의 독립 검증은 아직 받지 않았다. protocol-lock은 ready=false이고 **최종 baseline 2회는 미시작**이다. 검증과 발행 방법은 [IMPLEMENTATION.md](../../IMPLEMENTATION.md)를 따른다.
