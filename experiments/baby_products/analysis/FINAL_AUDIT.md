# Baby Products 최종 분석 전 점검

점검 대상은 `youngmin` 커밋 `764debc`의 결과입니다. 원본 세션별 CSV·manifest·로그는 변경하지 않았습니다. **기록 기반 비교 점검은 통과했으며, 아래 차이를 명시하는 조건으로 18개 결과의 기술적 비교 분석을 진행할 수 있습니다.**

## 통과한 점검

| 점검 | 결과 |
|---|---|
| 결과 수집 | A~L 12개 세션, 6개 기법 × 3개 백본 = 18개 조건, 누락·중복 없음 |
| 실행 완료 | 18개 모두 completed, exit_code=0; 해당 run의 최종 평가 로그 존재 |
| 원본 데이터 | 모든 세션의 train/valid/test/item_stats SHA-256이 일치 |
| 데이터 규모 | 사용자 150,777, 상품 36,013, train 939,529 / valid 150,777 / test 150,777 |
| 메타데이터 | 제공된 data-meta.json은 source 파일의 절대경로를 제외하면 동일; meta.json 해시 차이는 경로 차이 |
| 편집 예산 | baseline은 실제 0건, 다른 조건은 모두 46,976 edits |
| 편집 결과 | 삭제 892,553행 / 추가 986,505행 / baseline 939,529행 |
| 백본 간 편집 입력 | 같은 기법의 BPR·LightGCN·SASRec에 기록된 편집 train 해시가 일치 |
| 공통 설정 | seed 1, 임베딩 64, lr 0.001, 최대 300 epochs, eval_step=5, stopping_step=4, top-50 |
| 배치 크기 | 학습 로그에 기록된 train 2048 / eval 4096 일치 |
| SASRec 이력 길이 | 6개 모두 max_item_list_length=50 |
| 체크포인트 | 각 로그의 마지막 best-validation 복원 epoch·점수가 manifest 및 metrics.csv와 일치 |
| 평가 대상 | 18개 모두 150,777명, tail recall support는 K=10/20/50 모두 44,924명 |
| 지표 점검 | K=10/20/50 지표 유한값·범위 정상, coverage의 분모 일치, Recall·Coverage·Tail recall의 K별 단조성 정상 |

자동 점검 코드는 [audit_results.py](audit_results.py), 상세 기록은 [audit.json](audit.json)에 있습니다. 집계용 [audited_metrics.csv](audited_metrics.csv)는 원본 method 이름을 raw_method에 보존하고 분석용 이름만 정규화했습니다.

## 비교할 때 반드시 표시할 사항

### 1. CoSeRec은 모두 insert-only

F의 BPR·LightGCN과 J의 SASRec은 sub_frac=0, operator=insert, direction=add, top_n=20, history_length 가중치입니다. 편집 train의 해시는 세 백본 모두 `b764aac9f9a72bc64a75e2b187301bad67741ed7db161bb68024402aed2a42a8`입니다. J의 `coserec_insert`를 분석 이름 `coserec`으로 통합했습니다. 이전 insert+substitute 실행은 최종 CSV에 포함하지 않습니다. Video Games의 sub_frac=0.5 실험과는 기법 정의가 달라 그대로 같은 설정이라고 표현할 수 없습니다.

### 2. uniform_prune SASRec의 시퀀스 수정과 검증 사용자 4명 차이

G에서는 pruning으로 사용자 4명의 학습 이력이 모두 제거됐습니다. 원래 시퀀스 생성 코드는 이들의 테스트 행까지 누락시켰으므로, `yeji@9a6af50`의 수정으로 valid 이력이 남은 사용자도 순회하게 했습니다.

고정 코드 `9cf11dd`와 수정 코드 `9a6af50`을 **동일한 실제 baseline/uniform_prune 데이터로 직접 비교**했습니다.

- baseline: train/valid/test 시퀀스가 모두 동일.
- uniform_prune: train/valid 시퀀스가 동일하고, 기존 test 행도 그대로이며 누락됐던 test 행 4개만 추가(150,773 → 150,777).
- G의 valid 시퀀스는 학습 이력 0인 사용자를 제외한 150,773명입니다. baseline 및 다른 조건의 150,777명과 4명(약 0.0027%) 차이가 있습니다. 이 차이가 모델 선택에 전혀 영향을 주지 않았다고 단정할 수는 없습니다.
- 최종 test 평가 분모는 모든 조건에서 150,777명으로 같습니다. random_drop은 학습 이력이 0이 된 사용자가 없다고 K 기록에 명시돼 있습니다.

재현 코드는 [check_sequence_fix.py](check_sequence_fix.py), 확인 결과는 [sequence-check.json](sequence-check.json)에 있습니다. 공유 학습 코드 전체가 byte-identical하다고 표현하지 말고 G의 이 수정은 명시해야 합니다.

### 3. 두 가지 균등 무작위 삭제는 다른 정제 알고리즘이 아님

`random_drop`은 rng.choice, `uniform_prune`은 rng.permutation으로 균등 무작위 삭제를 구현합니다. 같은 분포의 다른 표본을 만드는 구현이며 실제 편집 파일 해시는 다릅니다. 두 결과 차이를 선호 신호를 이용하는 새로운 정제 기법의 우월성으로 해석하지 않습니다. 반면 `uniform_augmentation`은 random_add와 실제 입력까지 같아 추가 조건으로 세지 않았습니다.

### 4. seed와 실행 환경

모든 조건은 seed 1 한 번입니다. 순위와 상대 변화는 기술통계로 보고할 수 있으나 seed 간 분산·통계적 유의성·재현 안정성을 주장할 근거는 없습니다. 일부 SASRec 실행은 jemalloc, 컨테이너 재시작 후 재학습, 다른 CPU/PyTorch 빌드를 사용했습니다. 기록에는 동일 loss 재현 근거가 있지만 환경이 모두 동일했다고 표현할 수는 없습니다. 중단 시도는 최종 completed run과 구분했습니다.

## 점검 범위와 남은 한계

- 이 점검은 Git에 올라온 CSV·manifest·로그·기록된 해시를 대조한 것입니다. 다른 머신의 실제 top-50 CSV 18개를 전부 다시 받아 독립 재채점한 것은 아닙니다.
- 같은 데이터 해시는 모든 세션에서 일치하지만 원격 머신의 실제 파일을 여기서 전부 다시 읽어 계산하지는 않았습니다. G 시퀀스 검증은 이 머신에 존재하는 동일 해시의 실제 파일로 별도 수행했습니다.
- 모델 config의 모든 내부 키가 manifest에 기록된 것은 아닙니다. 비교한 공통 키와 배치 값은 일치하며, 나머지 구조는 동결 config 및 세션 문서의 기록에 의존합니다.
- 가중치의 외부 저장은 별도 점검 사항입니다. Git의 weights.json은 기록일 뿐, 모든 파일의 클라우드 다운로드·체크섬 검증이 완료됐음을 보장하지 않습니다. 지표 비교 준비와 가중치 영구 보관 완료를 구분해야 합니다.

## 재실행

저장소 루트의 준비된 Python 환경에서:

```bash
python experiments/baby_products/analysis/audit_results.py
# 실제 데이터와 uniform_prune 편집 파일이 있을 때만 추가 검증:
python experiments/baby_products/analysis/check_sequence_fix.py \
  --edited-train /workspace/experiments/baby_products/interventions/uniform_prune-s1/train_edited.csv
```
