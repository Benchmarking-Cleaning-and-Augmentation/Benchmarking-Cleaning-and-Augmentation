import csv,re
from pathlib import Path
from decimal import Decimal,localcontext
root=Path(__file__).resolve().parent
rows=[]
for seed in (1,2,3):
    with (root/f"seed_{seed}"/"metrics.csv").open() as f: row=next(csv.DictReader(f))
    assert int(row["backbone_seed"])==seed and int(row["hsd_seed"])==1
    rows.append(row)
fields=list(dict.fromkeys(k for row in rows for k in row))
with (root/"metrics_by_seed.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
summary=[]
with localcontext() as ctx:
    ctx.prec=50
    for metric in rows[0]:
        if not re.search(r"@(10|20|50)$",metric): continue
        vals=[Decimal(r[metric]) for r in rows];mean=sum(vals)/Decimal(3)
        std=(sum((v-mean)**2 for v in vals)/Decimal(2)).sqrt()
        summary.append(dict(metric=metric,mean=str(mean),std=str(std),ddof=1,n_seeds=3))
with (root/"metrics_summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["metric","mean","std","ddof","n_seeds"]);w.writeheader();w.writerows(summary)
