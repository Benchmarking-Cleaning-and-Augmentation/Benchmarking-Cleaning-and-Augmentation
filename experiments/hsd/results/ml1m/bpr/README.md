# ML-1M × HSD × BPR — 3-seed results

**n_seeds=3**. 세 seed 모두 학습·추천 생성·최종 평가 성공. 아래 표의 표준편차는 표본 표준편차(ddof=1)입니다.

| 테스트 @20 지표 | 평균 ± 표준편차 |
|---|---:|
| recall@20 | 0.09678573921 ± 0.001159714213 |
| ndcg@20 | 0.07756392193 ± 0.0004933597413 |
| arp@20 | 1112.549779 ± 46.36285172 |
| aplt@20 | 0.1366749448 ± 0.01754150662 |
| tail_recall@20 | 0.02377598459 ± 0.004743129961 |
| gini@20 | 0.8422961418 ± 0.01589786206 |
| coverage@20 | 0.6475409836 ± 0.03891130831 |

## Seed별 결과

- [seed 1](seed_1/README.md): BPR seed 1; HSD seed 1 고정.
- [seed 2](seed_2/README.md): BPR seed 2; HSD seed 1 고정.
- [seed 3](seed_3/README.md): BPR seed 3; HSD seed 1 고정.

## 비교 가능성과 제한

세 seed는 동일한 원본 train/valid/test/item_stats, 동일한 HSD 편집 train, 동일한 config/bpr.yaml과 실제 학습·평가 설정을 사용했습니다. BPR seed와 최적/종료 epoch만 다릅니다. HSD 편집 train SHA-256: `9c722bbae08521ebf9644a76aea599a52f00b012d74b477875fff0e930db7bd8`. HSD 정제 seed의 변동성을 측정한 실험은 아닙니다. 원본 데이터 분할 seed는 0입니다.

Seed 1 원본 CSV는 공통 seed 필드만 있었고 seed 2·3은 HSD/BPR seed를 별도 표기했습니다. 각 metrics.csv와 manifest.json에서 hsd_seed=1, backbone_seed를 명시했으며 원본 파일도 그대로 보관했습니다. Seed 1의 reuse stdout은 별도 로그가 없고 seed 2·3에는 reuse.log가 있습니다.

실행 출처는 사용자 첨부 코드 ZIP이며 Git commit은 미확인입니다. HSD 정제 모델 가중치는 첨부에 없고, 세 BPR 백본 최적 체크포인트는 모두 검증됐습니다. A–L 기존 폴더 형식은 yeji 커밋 `b473b6d560a6ea62e7663c5b63d0a4ad752084c7`에서 확인했습니다. [format-reference.json](format-reference.json)을 참조하세요. 세 seed의 Release 첨부파일 총 12개를 게시하고 GitHub에서 다시 내려받아 SHA-256 일치를 확인했습니다.

[metrics_by_seed.csv](metrics_by_seed.csv): 원래 정밀도의 seed별 전체 지표. [metrics_summary.csv](metrics_summary.csv): K=10·20·50의 평균, 표본 표준편차, ddof=1, n_seeds=3.

집계는 A–L과 같이 Decimal 50자리 문맥을 사용합니다. [aggregate_results.py](aggregate_results.py)로 다시 계산할 수 있습니다. 원본 지표 문자열은 그대로 유지합니다.

## Releases

- [seed 1 Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-ml1m-bpr-s1)
- [seed 2 Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-ml1m-bpr-s2)
- [seed 3 Release](https://github.com/Benchmarking-Cleaning-and-Augmentation/Benchmarking-Cleaning-and-Augmentation/releases/tag/hsd-ml1m-bpr-s3)
