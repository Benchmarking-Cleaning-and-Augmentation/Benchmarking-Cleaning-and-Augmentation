# 사용자 지정 보고서 결과 · 분석용 기준

사용자가 첨부한 `DS535_AX512_2026F_Team_8 (1).pdf`의 **3페이지 Table 2**를 MovieLens-1M·Amazon Video Games의 결과 출처로 선택했습니다. 원문 텍스트 추출과 PDF 페이지 시각 확인을 모두 수행했습니다. 파일 식별 정보와 SHA-256은 [source.json](source.json), 구조화한 표는 [table2_relative_changes.csv](table2_relative_changes.csv)에 있습니다. 원본 PDF 자체는 Git에 새로 올리지 않았습니다.

모든 값은 **LightGCN, @20, unchanged-data baseline 대비 상대 변화율(%)**입니다. 절대 Recall/Tail-Recall이나 퍼센트포인트 차이가 아닙니다.

| 기법 | ML-1M Recall Δ% | ML-1M Tail-Recall Δ% | Video Games Recall Δ% | Video Games Tail-Recall Δ% |
|---|---:|---:|---:|---:|
| Random −5% | -6.0 | -17.8 | -4.4 | +6.8 |
| LLaRD head drop | -6.6 | +16.9 | -3.4 | +11.9 |
| Head random drop | -8.4 | +7.5 | -4.3 | +10.1 |
| CoSeRec (Insert) | +2.8 | -3.7 | -2.6 | +5.1 |
| CoSeRec (Ins+Sub) | +0.2 | -4.1 | -1.9 | +6.0 |
| LLMRec | +4.0 | -35.3 | -0.8 | -9.9 |

## 정리 원칙

- MovieLens/Video Games를 포함한 보고서 기반 LightGCN 비교에서는 **이 표의 수치를 사용**합니다. 브랜치의 구형 노트북 문제를 이유로 이 보고서 수치를 제외하지 않습니다.
- 브랜치에서 수집한 CSV와 이 표는 출처를 구분해 보존합니다. 일부 수치가 다른 경우 보고서 값을 임의로 원본 CSV에서 재계산하거나 섞지 않습니다.
- Random −5%는 전체 train에서 무작위 5% 삭제하는 `uniform_prune`/`random_drop` 알고리즘 계열입니다. Head random drop은 head 상품 후보에서만 삭제하므로 구분합니다.
- CoSeRec Insert는 sub_frac=0, Ins+Sub는 sub_frac=0.5로 구분합니다. Baby Products의 최종 CoSeRec은 Insert에 대응합니다.
- 보고서의 표 제목은 single seed라고만 명시하고 **seed 번호는 적지 않습니다.** 사용자 요청은 seed 1 사용이지만, 이 PDF만으로 seed=1이라고 검증됐다고 기록하지 않습니다. 다중 seed 평균으로 해석하지 않습니다.
- 논문 초안의 향후 실험 계획은 실행 지시로 취급하지 않았습니다. 새 학습·다중 seed 실험을 시작하지 않았습니다.
- 원문 Table 2는 명목상 5% 조건을 제시하지만, 본문 4.4는 LLMRec을 모델 수준 개입이며 정확히 5% 데이터 편집과 일치하지 않는다고 설명합니다. LLMRec은 그 차이를 명시하며, 이전 지시에 따라 Baby Products에서 새 LLM 기반 학습은 실행하지 않습니다.
- 표에는 NDCG/ARP/APLT/Gini/Coverage의 값이나 BPR/SASRec별 결과가 없습니다. 없는 지표를 만들거나 다른 seed/기법의 수치로 채우지 않습니다.

Baby Products는 [검증된 18개 결과](../../baby_products/analysis/audited_metrics.csv) 중 LightGCN을 골라 각 조건의 자체 baseline 대비 상대 변화율을 계산하면 같은 축에서 제시할 수 있습니다. 분석용 기본 알고리즘은 baseline, 무작위 삭제, 무작위 추가, 반복 추가, CoSeRec으로 유지하고, PDF에만 있는 LLM 기반 행은 별도 참고 조건으로 표시할 수 있습니다. PDF에는 random_add·repeat_add 실험은 아직 수행하지 않았다고 명시돼 있으므로 이 표에서 해당 값을 얻을 수는 없습니다.
