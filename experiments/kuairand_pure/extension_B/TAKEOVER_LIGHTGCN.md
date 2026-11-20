# B의 Pure LightGCN을 A가 인계

사용자 지시로 **KuaiRand-Pure / random_drop / LightGCN / 학습 seed 1·2·3**만 A 머신에서 인계받는다. BPR·SASRec·Baby Products는 이 큐에 없다. B의 기존 3-seed 계획대로 random_drop 편집은 canonical seed 1 입력으로 고정한다. 따라서 모델 초기화·셔플·negative sampling의 RNG 분산만 측정한다.

B 머신은 사용하지 않는 CoSeRec 조건의 재생성 해시가 달라 전체 lock 검증에서 막혔다. A 머신은 기존 canonical 6종 편집을 보유하고 원본 ready lock verify가 통과하므로 lock 우회나 원본 코드 변경 없이 실행한다. 원격의 완료된 Pure random_drop LightGCN 결과는 인계 시점에 없었다. 다른 머신의 중간 가중치도 이 머신에서 접근할 수 없어 epoch 0부터 실행하며 재개했다고 표시하지 않는다.

- seed 1은 원래 L 검증된 `train.execute`를 그대로 호출하고 `results/session_B/`에 저장한다.
- seed 2·3은 B의 기존 `labelled_training_seed` context를 재사용하고 `results/extension_B/`에 저장한다. 모델 RNG·manifest·CSV seed만 바꾸고 수치 모델/학습/평가 함수는 그대로다. 확장 wrapper 자체가 원래 L 리뷰 대상이었다고 주장하지 않는다.
- `takeover_lightgcn.py`는 한 머신 한 큐 flock을 잡고 세 seed를 순차 실행한다. 각 실행에서 전체 ready lock을 재검사하고 완료 결과는 산출물 해시·seed·평가 분모를 확인한다. 최적 checkpoint 복원·점수 생성·평가까지 끝나야 completed다.
- 완료 seed마다 작은 결과·로그·환경·평균/표본 표준편차·가중치 보관 SHA를 커밋·푸시한다. 가중치와 점수 원본은 runtime에 보존하며 업로드 전 상태는 not_uploaded다.
- B는 이 인계 모델을 중복 실행하지 않는다. 공통 plan/lock은 변경하지 않으며 BPR의 소유권이나 상태를 임의로 변경하지 않는다.

```bash
python experiments/kuairand_pure/extension_B/takeover_lightgcn.py --dry-run
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u experiments/kuairand_pure/extension_B/takeover_lightgcn.py --publish
```

진행은 `results/extension_B/takeover-LightGCN-status.json`, seed별 지표와 집계는 같은 폴더의 `takeover-LightGCN-*.csv`를 확인한다. 실제 장기 실행은 백그라운드 큐로 유지한다.
