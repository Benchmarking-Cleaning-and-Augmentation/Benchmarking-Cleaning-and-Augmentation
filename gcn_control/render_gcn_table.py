"""GCN-only vs consensus table as PNG (Pillow + NanumGothic), sign-test framing.

    ../.recsys/bin/python render_gcn_table.py  -> ../../esther/LLMRec/results/GCN_CONTROL_TEAM_TABLE.{png,md}

Per cell: 3-seed mean of consensus and gcn (% vs same-seed baseline), the mean paired difference (gcn - consensus)
and how many of the 3 seeds share the majority sign. Below: pooled sign tests across datasets (Amazon 3 / all 4).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "esther" / "LLMRec" / "results" / "GCN_CONTROL_TEAM_TABLE"
FONT = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
FONT_B = "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"
S = 2
f = lambda size, bold=False: ImageFont.truetype(FONT_B if bold else FONT, size * S)

df = pd.read_csv(HERE / "gcn_control.csv")
df = df[df.trained]
METRICS = ("Recall", "NDCG", "TailRec")
MLABEL = {"Recall": "Recall@20", "NDCG": "NDCG@20", "TailRec": "TailRecall@20"}
AMZ, ALL = ["Baby", "CDs", "Video Games"], ["Baby", "CDs", "Video Games", "ML-1M"]


def paired(ds, direction, budget, m):
    g = df[(df.dataset == ds) & (df.direction == direction) & (df.budget == budget)]
    c, k = g[g.who == "consensus"].set_index("seed"), g[g.who == "gcn"].set_index("seed")
    d = np.array([k.loc[s, m + " %"] - c.loc[s, m + " %"] for s in (1, 2, 3)])
    return c[m + " %"].mean(), k[m + " %"].mean(), d, g.overlap.mean()


rows = []
for ds in ("ML-1M", "Video Games", "Baby", "CDs"):
    for direction in ("drop", "swap"):
        for budget in sorted(df[df.dataset == ds].budget.unique(), reverse=True):
            label = ds if ds != "Baby" else ("Baby 3.8%" if budget == 0.05 else "Baby 2.5%")
            cells = {m: paired(ds, direction, budget, m) for m in METRICS}
            rows.append((label, direction, cells))

sign = []  # pooled sign tests at the matched 5% budget
for direction in ("drop", "swap"):
    for m in ("Recall", "NDCG"):
        line = [f"{direction} {MLABEL[m]}"]
        for name, lst in (("Amazon 3개", AMZ), ("4개 전부", ALL)):
            d = np.concatenate([paired(ds, direction, 0.05, m)[2] for ds in lst])
            neg, n = int((d < 0).sum()), len(d)
            line.append((neg, n, binomtest(neg, n, 0.5).pvalue))
        sign.append(line)

# ---------- markdown ----------
md = ["# GCN 단독 vs LLM+GCN 합의 (LightGCN, 3시드 평균, 같은 시드 baseline 대비 %)", "",
      "제거 개수를 합의 run과 똑같이 맞춘 뒤, 제거 조건에서 LLaRD(LLM) 조건만 뺀 것이 GCN 단독. "
      "차이 = 시드별로 짝지은 (GCN 단독 − 합의)의 평균, 괄호는 3시드 중 같은 방향인 수. Baby는 3.8%(합의 후보 상한)와 2.5% 둘 다.", "",
      "| 데이터셋 | 편집 | Recall: 합의 | GCN 단독 | 차이 | NDCG: 합의 | GCN 단독 | 차이 | TailRecall: 합의 | GCN 단독 | 차이 | 제거 집합 겹침 |",
      "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for label, direction, cells in rows:
    parts = []
    for m in METRICS:
        c, k, d, _ = cells[m]
        same = max(int((d < 0).sum()), int((d > 0).sum()))
        cell = f"{d.mean():+.1f} ({same}/3)"
        parts += [f"{c:+.1f}", f"{k:+.1f}", f"**{cell}**" if same == 3 else cell]
    md.append(f"| {label} | {direction} | " + " | ".join(parts) + f" | {100 * cells['Recall'][3]:.0f}% |")
md += ["", "## 부호 검정 (같은 시드 짝의 차이 방향만 셈, 5% 예산)", "",
       "| | Amazon 3개 (9쌍) | 4개 전부 (12쌍) |", "| --- | --- | --- |"]
for name, (na, n1, p1), (nb, n2, p2) in sign:
    md.append(f"| {name}: GCN 단독이 낮은 쌍 | {na}/{n1} (p={p1:.3f}) | {nb}/{n2} (p={p2:.3f}) |")
md += ["", "- drop에서는 Amazon 세 데이터셋 9쌍 모두 GCN 단독의 Recall이 낮음(p=0.004). ML-1M은 방향이 섞여 정확도 차이 없음.",
       "- swap은 CDs·Video Games에서만 일관되게 GCN 단독이 낮고(6/6), Baby·ML-1M은 차이 없음 → 묶으면 p=0.18.",
       "- TailRecall은 어느 쪽도 일관된 방향이 없음(GCN 단독이 더 올리는 곳은 그만큼 Recall을 잃는 곳)."]
(OUT.with_suffix(".md")).write_text("\n".join(md) + "\n")
(HERE / "GCN_CONTROL_TEAM_TABLE.md").write_text("\n".join(md) + "\n")

# ---------- png ----------
col_w = [120, 60] + [78, 78, 112] * 3 + [78]
row_h, head_h1, head_h2, title_h = 34, 30, 30, 60
sign_h = 30 * (len(sign) + 2) + 16
note_h = 70
W = sum(col_w) + 40
H = title_h + head_h1 + head_h2 + row_h * len(rows) + sign_h + note_h + 10
img = Image.new("RGB", (W * S, H * S), "white")
dr = ImageDraw.Draw(img)
BLUE, GREY, LINE = (31, 73, 125), (90, 90, 90), (200, 200, 200)
GOOD, BAD, NEUTRAL = (222, 240, 222), (250, 226, 222), (242, 242, 242)


def text(x, y, s, font, fill=(20, 20, 20), anchor="mm"):
    dr.text((x * S, y * S), s, font=font, fill=fill, anchor=anchor)


x0, y = 20, 10
text(x0, y + 12, "GCN 단독 vs LLM+GCN 합의 편집  (LightGCN, 3시드 평균, 같은 시드 baseline 대비 %)", f(17, True), BLUE, "lm")
text(x0, y + 38, "제거 개수는 합의 run과 동일. GCN 단독 = 제거 조건에서 LLaRD(LLM) 조건만 제거. 차이 = 같은 시드끼리 짝지은 (GCN 단독 - 합의) 평균, 괄호 = 3시드 중 같은 방향인 수",
     f(12), GREY, "lm")
y = title_h
xs = np.cumsum([x0] + col_w)
dr.rectangle([x0 * S, y * S, (W - 20) * S, (y + head_h1 + head_h2) * S], fill=(236, 240, 246))
for gi, m in enumerate(METRICS):
    a, b = xs[2 + 3 * gi], xs[5 + 3 * gi]
    text((a + b) / 2, y + head_h1 / 2, MLABEL[m], f(13, True), BLUE)
    dr.line([(a + 6) * S, (y + head_h1 - 4) * S, (b - 6) * S, (y + head_h1 - 4) * S], fill=BLUE, width=S)
y2 = y + head_h1
heads = ["데이터셋", "편집"] + ["합의", "GCN 단독", "차이 (같은 방향)"] * 3 + ["제거 집합\n겹침"]
for i, h in enumerate(heads):
    text((xs[i] + xs[i + 1]) / 2, y2 + head_h2 / 2, h, f(11 if "방향" in h else 12, True), (40, 40, 40))
y = y2 + head_h2
dr.line([x0 * S, y * S, (W - 20) * S, y * S], fill=(120, 120, 120), width=S)

prev_ds = None
for label, direction, cells in rows:
    ds_name = label.split(" ")[0]
    if prev_ds and ds_name != prev_ds:
        dr.line([x0 * S, y * S, (W - 20) * S, y * S], fill=LINE, width=S)
    prev_ds = ds_name
    text((xs[0] + xs[1]) / 2, y + row_h / 2, label, f(12, True))
    text((xs[1] + xs[2]) / 2, y + row_h / 2, direction, f(12))
    for gi, m in enumerate(METRICS):
        c, k, d, _ = cells[m]
        text((xs[2 + 3 * gi] + xs[3 + 3 * gi]) / 2, y + row_h / 2, f"{c:+.1f}", f(12))
        text((xs[3 + 3 * gi] + xs[4 + 3 * gi]) / 2, y + row_h / 2, f"{k:+.1f}", f(12))
        neg, pos = int((d < 0).sum()), int((d > 0).sum())
        same = max(neg, pos)
        cx0, cx1 = xs[4 + 3 * gi], xs[5 + 3 * gi]
        if same == 3:
            fill = NEUTRAL if m == "TailRec" else (GOOD if neg == 3 else BAD)
            dr.rectangle([(cx0 + 3) * S, (y + 4) * S, (cx1 - 3) * S, (y + row_h - 4) * S], fill=fill)
        text((cx0 + cx1) / 2, y + row_h / 2, f"{d.mean():+.1f}  ({same}/3)", f(12, same == 3))
    text((xs[11] + xs[12]) / 2, y + row_h / 2, f"{100 * cells['Recall'][3]:.0f}%", f(12), GREY)
    y += row_h
dr.line([x0 * S, y * S, (W - 20) * S, y * S], fill=(120, 120, 120), width=S)

# sign-test block
y += 12
text(x0, y + 10, "부호 검정: 같은 시드 짝에서 GCN 단독이 더 낮은 쌍의 수 (5% 예산, 효과가 없다면 동전 던지기와 같음)", f(13, True), BLUE, "lm")
y += 30
sx = [x0, x0 + 260, x0 + 260 + 230, x0 + 260 + 460]
dr.rectangle([x0 * S, y * S, sx[3] * S, (y + 28) * S], fill=(236, 240, 246))
for i, h in enumerate(["", "Amazon 3개 (9쌍)", "4개 전부 (12쌍)"]):
    text((sx[i] + sx[i + 1]) / 2, y + 14, h, f(12, True), (40, 40, 40))
y += 28
for name, (na, n1, p1), (nb, n2, p2) in sign:
    text(sx[0] + 8, y + 15, name, f(12, True), anchor="lm")
    for i, (k_, n_, p_) in enumerate(((na, n1, p1), (nb, n2, p2))):
        s_ = f"{k_}/{n_}   p = {p_:.3f}"
        if p_ < 0.05:
            dr.rectangle([(sx[i + 1] + 8) * S, (y + 3) * S, (sx[i + 2] - 8) * S, (y + 27) * S], fill=GOOD)
        text((sx[i + 1] + sx[i + 2]) / 2, y + 15, s_, f(12, p_ < 0.05))
    y += 30
dr.line([x0 * S, y * S, sx[3] * S, y * S], fill=LINE, width=S)

y += 10
notes = ["초록 칸: 3시드 모두 GCN 단독이 낮음(합의가 정확도에서 더 좋음). 회색: TailRecall이 3시드 모두 같은 방향. 색 없음: 시드마다 방향이 엇갈려 차이 없음으로 봄.",
         "drop: Amazon 세 데이터셋 9쌍 모두 GCN 단독의 Recall이 낮음(p=0.004). ML-1M은 방향이 섞여 정확도 차이 없음.",
         "swap: CDs·Video Games에서만 일관되게 GCN 단독이 낮고(6/6), Baby·ML-1M은 차이 없음. TailRecall은 GCN 단독이 더 올리는 곳이 있으나 그만큼 Recall을 잃음."]
for i, n_ in enumerate(notes):
    text(x0, y + 8 + 20 * i, n_, f(11), GREY, "lm")
img = img.resize((W, H), Image.LANCZOS)
img.save(OUT.with_suffix(".png"), dpi=(144, 144))
print(OUT.with_suffix(".png"), img.size)
