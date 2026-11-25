# 분할 파일 복원

DOWNLOADS.md에서 해당 그룹의 조각을 모두 다운로드하세요. Python 표준 라이브러리만 필요합니다.

```bash
python restore.py --group BPR_best --parts-dir /path/to/parts
python restore.py --group BPR_topk_gzip --parts-dir /path/to/parts
python restore.py --group LightGCN_best --parts-dir /path/to/parts
python restore.py --group LightGCN_topk_gzip --parts-dir /path/to/parts
```

완료된 그룹만 downloads.json에 들어갑니다. 모든 조각 및 복원 파일의 SHA-256/bytes를 검증합니다. `.csv.gz`는 gzip으로 해제할 수 있습니다.
