# CoSeRec 결과 (A100, 2026-11-02)

> 전체 보고서는 [루트 README](../README.md) 맨 위에 있습니다.

CoSeRec 증강(Insert + Substitute, `sub_frac 0.5`, budget 5%, seed 1)을
ML-1M / Amazon Video Games × BPR / LightGCN / SASRec 으로 돌린 결과.
서버가 회수되기 전에 다시 만들 수 없는 것(지표, top-K, 로그)을 보존한다.

## 폴더

| 경로 | 내용 |
|---|---|
| `results_ml1m.csv`, `results_amazon_video_games.csv` | `src/evaluate.py` 채점 결과 (coserec 만) |
| `comparison_vs_baseline.csv` | baseline 대비 지표와 상대 변화율(%) |
| `baseline_colab_t4_results.csv` | 비교에 쓴 baseline (동료 Drive, Colab T4 측정) |
| `runs/<dataset>/<run>/manifest.json` | 증강·학습 설정 (operator, eval_step, best_epoch …) |
| `runs/<dataset>/<run>/topk.csv.xz` | top-50 추천 목록. `pd.read_csv("…/topk.csv.xz")` 로 바로 읽힘 → 재학습 없이 재채점 가능 |
| `logs/<dataset>/` | run 별 학습 로그 + 드라이버 로그 |

체크포인트와 top-200 목록은 `artifacts/coserec-a100-ckpt` 브랜치에 있다. `train_edited.csv`는 올리지 않았다.
`train_edited.csv`는 `--seed 1`로 결정적으로 재생성된다.

재채점 예:
```bash
mkdir -p runs/x && xz -dc results_a100/runs/ml1m/coserec-5pct-BPR-s1/topk.csv.xz > runs/x/topk.csv
cp results_a100/runs/ml1m/coserec-5pct-BPR-s1/manifest.json runs/x/
python3 src/evaluate.py --data data/ml1m --run runs/x --results /tmp/rescore.csv
```

## 설정

- ML-1M: backbone yaml 그대로 (eval_step 1, stopping_step 10) — ML-1M baseline 과 동일.
- Amazon: `--eval_step 5 --stopping_step 4` — Amazon baseline manifest 와 동일.
  (검증 1회가 수 분이라 baseline 도 이렇게 돌렸다. 이번에 `run_grid.py`/`run_backbone.py`에 `--eval_step` 추가.)

## 결과 (@20, baseline 대비 상대 변화 %)

| 데이터셋 | 백본 | Recall | NDCG | ARP ↓ | Gini ↓ | Coverage ↑ | APLT ↑ | Tail recall ↑ |
|---|---|---|---|---|---|---|---|---|
| ML-1M | BPR | −1.1 | −1.4 | −1.5 | −0.9 | +5.4 | +7.1 | +2.5 |
| ML-1M | LightGCN | +0.2 | −0.5 | −0.8 | −0.8 | +4.2 | +3.5 | −3.9 |
| ML-1M | SASRec | +2.4 | +2.6 | +2.4 | +1.0 | −1.1 | −2.1 | +0.3 |
| Amazon | BPR | +2.2 | +1.0 | **+15.4** | +3.1 | −5.9 | **−15.9** | −5.9 |
| Amazon | LightGCN | −1.9 | −2.6 | −6.4 | −1.5 | **+18.3** | **+17.3** | +6.2 |
| Amazon | SASRec | +1.2 | +1.1 | −2.0 | −5.2 | **+39.1** | **+23.8** | **+15.8** |

- 정확도는 6개 모두 ±2.6% 이내 → 정확도 손실 없음.
- 인기 편향은 4/6 에서 완화. Amazon LightGCN·SASRec 에서 다양성 대폭 증가.
- **Amazon BPR 만 편향 악화** (ARP +15%, APLT −16%). 같은 증강 데이터로 LightGCN·SASRec 은 좋아졌으니 데이터 탓만은 아님 — 후속 확인 필요.

## 해석할 때 주의

1. **GPU 가 다름**: baseline 은 Colab T4, coserec 은 A100. ~2% 이내 차이는 노이즈로 볼 것.
   공정 비교가 필요하면 같은 서버에서 `METHODS="baseline" bash coserec_a100.sh`.
2. **학습 길이 차이**: SASRec 은 coserec 쪽이 훨씬 오래 학습 (ML 51→107, Amazon 14→74 epoch).
   Amazon SASRec 의 큰 개선 일부는 학습 길이 효과일 수 있음.
3. seed 1 개.

## 실행 기록

- ML-1M SASRec 과 Amazon BPR 은 05:58 에 Claude Code 세션 종료로 프로세스가 같이 죽어 처음부터 다시 돌림
  (이후 `setsid nohup` 으로 분리 실행).
- Amazon 은 07:05 부터 백본 3개를 병렬로 돌렸는데, 전체 랭킹 검증이 GPU 를 꽉 써서
  검증 1회가 230s → 640s 로 느려졌다. 병렬 이득은 거의 없었음 → `amazon_parallel.sh` 주석 참고.
