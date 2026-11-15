# MovieLens / Amazon Video Games · 과거 브랜치 결과 수집

## 최신 사용자 선택

사용자가 제공한 보고서의 Table 2를 두 데이터셋의 LightGCN 비교 결과로 사용합니다. [PDF 표 추출 결과와 사용 원칙](report/README.md)을 우선 확인하세요. 아래는 브랜치 자료의 수집 이력·출처 분류이며, 보고서 결과를 배제하라는 뜻이 아닙니다. 과거 결과도 사용하라는 사용자 지시를 반영해 값은 모두 보존합니다.

원격 브랜치 14개를 조사해 **seed 1만** 수집했습니다. seed 평균표를 seed 1로 대체하지 않았고, 같은 파일이 여러 브랜치에 복사된 경우 독립 실험으로 중복 계산하지 않았습니다. 이번 작업은 과거 결과의 수집·분류이며 전체 데이터셋 비교 해석은 아직 수행하지 않았습니다.

## 기본 수집 결과 · 원본 CSV

[historical_seed1.csv](historical_seed1.csv)에 다음 12건을 모았습니다.

| 데이터셋 | baseline | CoSeRec | 합계 |
|---|---|---|---:|
| MovieLens-1M (`ml1m`) | BPR, LightGCN, SASRec | BPR, LightGCN, SASRec | 6 |
| Amazon Video Games | BPR, LightGCN, SASRec | BPR, LightGCN, SASRec | 6 |

출처는 `method/coserec@9cf11dda8828b9aabf1a92ebcd8284789b05da2e`의 `results_a100/`입니다. baseline은 동료 Colab T4 CSV를 보존한 것이고, CoSeRec은 A100에서 학습한 CSV·manifest·로그·추천 파일이 기록돼 있습니다. 각 행에 원본 branch·commit·path·blob ID를 붙였으며 원본 CSV와 CoSeRec manifest는 [sources/method_coserec/](sources/method_coserec/)에 보존했습니다.

- MovieLens-1M: 사용자 6,040명, 상품 3,416개, 원본 train 799,721건, 편집 예산 39,986 edits.
- Amazon Video Games: 사용자 94,762명, 상품 25,612개, 원본 train 625,062건, 편집 예산 31,253 edits.
- MovieLens는 temporal per-user 80/10/10, Video Games는 공식 5-core leave-last-out입니다. 데이터셋마다 분할 방식·정답 수가 다르므로 절대 Recall/NDCG를 같은 난이도의 수치처럼 비교하지 않습니다.
- MovieLens CoSeRec의 eval_step=1/stopping_step=10, Video Games는 5/4입니다. baseline CSV의 MovieLens 두 설정은 비어 있고, 당시 README가 baseline과 같다고 기록합니다. 미기록 필드를 임의로 채우지 않았습니다.
- baseline의 Colab T4와 CoSeRec의 A100은 하드웨어가 다릅니다. 단일 seed의 작은 성능 차이로 통계적 유의성을 주장하지 않습니다.

## Baby Products와 CoSeRec 정의가 다름

**과거 MovieLens/Video Games CoSeRec은 insert+substitute, sub_frac=0.5입니다. Baby Products는 insert-only, sub_frac=0입니다.** 전자는 추가·삭제를 합해 5% 예산을 사용해 train이 2.5% 순증가하고, 후자는 5%를 모두 삽입해 train이 5% 증가합니다. 이들을 동일 알고리즘·동일 증강량의 데이터셋 간 비교로 합치면 안 됩니다. 수집 CSV의 variant 열로 구분했습니다. 과거 데이터를 insert-only로 재실행하지 않았습니다.

## 예전 MovieLens 결과 8건 · 기본 비교에서 제외

`yunji`, `yeji`, `bonwoo` 및 다른 브랜치들의 `notebooks/pipeline.ipynb`는 모두 같은 blob `17ca069bf0fe1f3b61abde9df13acd2d5823e6fd`입니다. 노트북의 BPR/LightGCN × baseline/random_drop/repeat_add/random_add 8개 수치가 `reference/ml1m_seed1.json`과 일치함을 직접 확인했습니다. `verify_colab.ipynb`에서는 추가 학습 결과 표를 찾지 못했습니다.

이 reference 자체가 다음 문제를 명시합니다.

1. 최적 체크포인트를 복원하지 않고 마지막 epoch의 가중치로 추천을 생성했습니다.
2. random_add는 검증·테스트 쌍이 유입될 수 있었습니다(당시 문서상 약 195개).
3. 코드가 수정된 뒤 결과를 갱신해야 한다는 기록이 남아 있습니다.

따라서 [legacy_seed1_excluded.csv](legacy_seed1_excluded.csv)에 원본 수치를 보존하되 기본 비교에 섞지 않았습니다. baseline은 더 최신의 Colab T4 보존 CSV와도 수치가 달라 자동 덮어쓰기하지 않았습니다. 위험 설명 원본은 [ml1m_seed1_legacy.json](sources/ml1m_seed1_legacy.json), 노트북 대조 근거는 [legacy_notebook_evidence.json](legacy_notebook_evidence.json)입니다. 이 8건을 새 CSV 12건과 합쳐 모두 검증된 20건이라고 세지 않습니다.

## Markdown만 남은 보조 결과

`bonwoo/llard/README.md`의 seed 1 표에는 두 데이터셋의 baseline 6건과 head_random_drop 6건이 있습니다. [auxiliary_rounded_seed1.csv](auxiliary_rounded_seed1.csv)에 별도로 보존했습니다. 반올림된 표이며 원본 CSV·manifest가 해당 브랜치에는 없으므로 기본 baseline을 대체하지 않습니다.

`head_random_drop`은 **head 상품의 상호작용에서만 삭제**하므로, 전체 상호작용을 대상으로 하는 `random_drop`/`uniform_prune`과 다른 조건입니다. 기본 5개 알고리즘 표에 같은 무작위 삭제로 통합하지 않습니다. 이전 사용자 지시에 따라 LLaRD·LLMRec 결과는 기본 수집에서 제외했습니다. `esther` 브랜치에는 LLMRec 관련 다중 seed 요약이 있지만 요청한 비LLM 기법의 동일 구현 결과로 사용하지 않았습니다.

## 찾지 못한 결과

- MovieLens/Video Games의 `uniform_prune` 실행 결과는 원격 브랜치들에 없었습니다. `yeji`에는 구현 코드만 있고 실행 결과 CSV나 해당 노트북 출력이 없습니다.
- Video Games의 random_drop/random_add/repeat_add 원본 결과 CSV도 찾지 못했습니다.
- MovieLens의 세 대조군은 위 legacy BPR/LightGCN 기록 외에 수정 후 갱신된 CSV나 SASRec 결과를 찾지 못했습니다.

결과가 개인 Drive나 무시된 로컬 `results/`에만 있다면 Git 브랜치 검색으로는 확보할 수 없습니다. 없는 결과를 0이나 다른 기법 수치로 채우거나 seed 평균으로 대신하지 않았습니다.

## 재현·추적

[branch_inventory.json](branch_inventory.json)은 조사한 모든 원격 브랜치의 커밋과 후보 파일 blob을 기록합니다. `artifacts/coserec-a100-ckpt`는 체크포인트·추천 목록 보관 브랜치이며 별도 지표 CSV가 없습니다. `results_a100/comparison_vs_baseline.csv`는 이미 수집한 baseline/CoSeRec에서 파생된 비교표라 새로운 run으로 세지 않았습니다.

원격 브랜치를 fetch한 뒤 저장소 루트에서 실행합니다.

```bash
python experiments/cross_dataset/collect_seed1.py
```

현재 Baby Products의 검증된 18건은 [기존 점검 결과](../baby_products/analysis/FINAL_AUDIT.md)와 [audited_metrics.csv](../baby_products/analysis/audited_metrics.csv)에 그대로 있으며, 과거 결과와 variant·데이터셋을 구분해 후속 분석에 사용할 수 있습니다.
