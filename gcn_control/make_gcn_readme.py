"""Build the README for the gcn_control folder on the esther branch from gcn_control{,_raw}.csv.

    ../.recsys/bin/python make_gcn_readme.py [--out ../repo-esther/gcn_control/README.md]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ORDER = ["ML-1M", "Video Games", "Baby", "CDs"]
AMZ = ["Baby", "CDs", "Video Games"]
COND = [("drop", "consensus", "합의 drop"), ("drop", "gcn", "GCN 단독 drop"),
        ("swap", "consensus", "합의 swap"), ("swap", "gcn", "GCN 단독 swap")]


def mean_sd(v, nd=4):
    return f"{v.mean():.{nd}f} ± {v.std(ddof=0):.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "repo-esther" / "gcn_control" / "README.md"))
    a = ap.parse_args()
    raw = pd.read_csv(HERE / "gcn_control_raw.csv")
    pct = pd.read_csv(HERE / "gcn_control.csv")
    pct = pct[pct.trained]

    L = ["# GCN 단독 제거 대조군 (GCN-only removal control)", "",
         "LLaRD+GCN 합의 편집(`consensus_drop` / `consensus_swap`, `bonwoo` 브랜치)에서 **LLaRD(LLM) 조건만 뺀** 대조군입니다. "
         "teacher LightGCN이 낮게 보는(teacher_pct < 0.5) head 상호작용을 합의 run과 **같은 개수**만큼 teacher_pct 순으로 지웁니다(`gcn_drop`). "
         "`gcn_swap`은 거기에 합의 swap과 같은 규칙으로 유저당 제거 수만큼 teacher 상위 tail 아이템을 추가합니다. "
         "팀 파이프라인(RecBole LightGCN, `bc_train.sbatch`)으로 4개 데이터셋 × 3시드, 50 run.", "",
         "질문: 합의 편집이 정확도를 지키며 tail을 올리는 공로가 CF 점수에만 있는가, LLM 조건이 실제로 기여하는가.", "",
         "## 한눈에 보기 (3시드 평균 절대값, 괄호는 같은 시드 baseline 대비 %)", "",
         "예산은 합의 후보 상한에 맞춘 값(ML-1M 3.79%, Baby 3.80%, Video Games·CDs 5%). "
         "제거 개수는 합의와 GCN 단독이 같고, 지우는 집합은 19~34%만 겹침. 굵은 글씨 = 같은 편집에서 합의·GCN 단독 중 더 좋은 쪽(세 시드 모두 같은 방향일 때만).", "",
         "| 데이터셋 | 지표 | LightGCN baseline | 합의 drop | GCN 단독 drop | 합의 swap | GCN 단독 swap |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for ds in ORDER:
        r = raw[(raw.dataset == ds) & (raw.budget.astype(str).isin(["0.05", "-"]))]
        p = pct[(pct.dataset == ds) & (pct.budget == 0.05)]
        for m_raw, m_pct, m_name in (("recall@20", "Recall", "Recall@20"), ("tail_recall@20", "TailRec", "TailRecall@20")):
            b = r[r.who == "baseline"][m_raw].mean()
            cells = {}
            for direction, who, _ in COND:
                rr = r[(r.direction == direction) & (r.who == who)][m_raw].mean()
                pp = p[(p.direction == direction) & (p.who == who)][m_pct + " %"].mean()
                cells[(direction, who)] = (rr, pp)
            # bold the winner within each direction when all three seeds agree
            bold = set()
            for direction in ("drop", "swap"):
                c = p[(p.direction == direction) & (p.who == "consensus")].set_index("seed")[m_pct + " %"]
                k = p[(p.direction == direction) & (p.who == "gcn")].set_index("seed")[m_pct + " %"]
                d = (k - c).dropna()
                if len(d) == 3 and (d < 0).all():
                    bold.add((direction, "consensus"))
                elif len(d) == 3 and (d > 0).all():
                    bold.add((direction, "gcn"))
            row = [ds if m_raw == "recall@20" else "", m_name, f"{b:.4f}"]
            for direction, who, _ in COND:
                rr, pp = cells[(direction, who)]
                s = f"{rr:.4f} ({pp:+.1f}%)"
                row.append(f"**{s}**" if (direction, who) in bold else s)
            L.append("| " + " | ".join(row) + " |")
    L.append("")

    # per-dataset full absolute tables
    L += ["## 데이터셋별 전체 지표 (절대값, 3시드 평균 ± 표준편차, original train+valid mask)", ""]
    for ds in ORDER:
        g = raw[raw.dataset == ds]
        L += [f"### {ds}", "", "| 조건 | Recall@20 | NDCG@20 | TailRecall@20 | Coverage@20 | APLT@20 | ARP@20 |", "| --- | --- | --- | --- | --- | --- | --- |"]
        b = g[g.who == "baseline"]
        L.append(f"| LightGCN baseline | {mean_sd(b['recall@20'])} | {mean_sd(b['ndcg@20'])} | {mean_sd(b['tail_recall@20'])} | {mean_sd(b['coverage@20'], 3)} | {mean_sd(b['aplt@20'], 3)} | {mean_sd(b['arp@20'], 1)} |")
        for (direction, budget), gg in g[g.who != "baseline"].groupby(["direction", "budget"], sort=False):
            for who, name in (("consensus", "합의 (LLaRD+GCN)"), ("gcn", "GCN 단독")):
                d = gg[gg.who == who]
                if len(d) == 0:
                    continue
                L.append(f"| {direction} {float(budget):g} · {name} | {mean_sd(d['recall@20'])} | {mean_sd(d['ndcg@20'])} | {mean_sd(d['tail_recall@20'])} | {mean_sd(d['coverage@20'], 3)} | {mean_sd(d['aplt@20'], 3)} | {mean_sd(d['arp@20'], 1)} |")
        L.append("")

    # sign test
    def diffs(lst, direction, m):
        out = []
        for ds in lst:
            g = pct[(pct.dataset == ds) & (pct.direction == direction) & (pct.budget == 0.05)]
            c, k = g[g.who == "consensus"].set_index("seed"), g[g.who == "gcn"].set_index("seed")
            out += [k.loc[s, m + " %"] - c.loc[s, m + " %"] for s in (1, 2, 3)]
        return np.array(out)
    L += ["## 부호 검정 (같은 시드 짝에서 GCN 단독이 더 낮은 쌍의 수, 5% 예산)", "",
          "데이터셋 안에서는 시드 3개라 t-test 힘이 약하므로, 같은 시드끼리 짝지은 차이의 **방향**만 세는 부호 검정을 씁니다. 효과가 없다면 동전 던지기와 같습니다.", "",
          "| | Amazon 3개 (9쌍) | 4개 전부 (12쌍) |", "| --- | --- | --- |"]
    for direction in ("drop", "swap"):
        for m in ("Recall", "NDCG"):
            cells = []
            for lst in (AMZ, AMZ + ["ML-1M"]):
                d = diffs(lst, direction, m)
                neg = int((d < 0).sum())
                cells.append(f"{neg}/{len(d)} (p={binomtest(neg, len(d), 0.5).pvalue:.3f})")
            L.append(f"| {direction} {m}@20 | " + " | ".join(cells) + " |")

    L += ["", "## 파일", "",
          "- `interventions/_consensus.py`: `bonwoo` 브랜치의 합의 편집 코드에 `USE_LLM` 플래그를 추가한 것(`gcn_*`는 `is_noise`를 전부 True로 두어 LLaRD 조건만 끔). `consensus_drop` 출력은 패치 전후 동일함을 확인. `gcn_drop.py`, `gcn_swap.py`는 얇은 래퍼.",
          "- `make_gcn_grid.py`: 합의 run과 제거 개수를 맞춘 gcn/consensus 편집 생성 + 잡 목록. `gcn_prep.sbatch`: Amazon seed 2·3 teacher 점수(`teacher_scores.py`) 생성 후 seed 2·3 array 제출. `bc_train.sbatch`: 팀 파이프라인 학습·평가(경로는 서버 기준이라 바꿔 써야 함).",
          "- `fixed_mask_eval.py`: 원본 train+valid 마스크로 재평가. `gcn_control.py`: run별 지표에서 % 변화·절대값 표 생성. `make_gcn_readme.py`: 이 README 생성. `render_gcn_table.py`: 팀 공유용 표 이미지.",
          "- run별 지표(fixed-mask csv, manifest)와 시드별 표는 서버 `team/budget_curve/`에 있고 요청하면 올리겠습니다.", ""]
    Path(a.out).write_text("\n".join(L))
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main()
