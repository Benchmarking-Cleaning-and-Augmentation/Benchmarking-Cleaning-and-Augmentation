# CoSeRec A100 체크포인트 (2026-11-02)

`method/coserec` 의 CoSeRec 실험(insert+substitute, `sub_frac 0.5`, budget 5%, seed 1)에서
나온 RecBole best-validation 체크포인트. 지표·top-K·로그는 `method/coserec` 의 `results_a100/`.

코드와 기록이 섞이지 않게 **고아(orphan) 브랜치**로 따로 둔다 — main 에 merge 하지 말 것.

## 받기

```bash
git fetch origin artifacts/coserec-a100-ckpt
git worktree add ../ckpt origin/artifacts/coserec-a100-ckpt   # 또는 git archive
cd ../ckpt
# GitHub 100MB 제한 때문에 나눠 둔 파일 합치기
cat amazon_video_games/coserec-5pct-LightGCN-s1/LightGCN-*.pth.part* \
  > amazon_video_games/coserec-5pct-LightGCN-s1/LightGCN-Nov-02-2026_07-06-03.pth
sha256sum -c SHA256SUMS.txt
```

## 재학습 없이 top-K 뽑기

체크포인트는 학습 때와 같은 데이터셋 구성(= 같은 `train_edited.csv`)이 있어야 RecBole 의
id 매핑이 맞는다. `train_edited.csv` 는 seed 로 결정적이라 다시 만들면 된다.

```bash
python3 src/interventions/coserec.py --data data/ml1m --out runs/coserec-5pct-BPR-s1 \
    --budget_frac 0.05 --seed 1
python3 src/run_backbone.py --data data/ml1m --run runs/coserec-5pct-BPR-s1 --backbone BPR \
    --seed 1 --config config/bpr.yaml --topk 200 \
    --export_only <ckpt.pth> --topk_out topk200.csv
```

(`run_grid.py` 로 만든 run 이라면 `train_edited.csv` 를 만드는 정확한 명령은 각 run 의
`manifest.json` 과 `run_grid.py` 의 개입 단계 참고.)

top-200 목록은 이미 뽑아 두었다: 이 브랜치의 `<dataset>/<run>/topk200.csv.xz`
(`pd.read_csv` 로 바로 읽힘, rank 1~50 은 `results_a100` 의 top-50 과 동일함을 확인).
