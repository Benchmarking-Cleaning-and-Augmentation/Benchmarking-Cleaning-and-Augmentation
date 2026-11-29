from pathlib import Path
import csv, statistics, json
root = Path(__file__).resolve().parent
rows = []
for seed in [1, 2, 3]:
    folder = root / f"seed_{seed}"
    status = json.loads((folder / "training-status.json").read_text())
    assert all(status[key] for key in ["training_succeeded", "top50_export_succeeded", "final_evaluation_succeeded"])
    with (folder / "metrics.csv").open(newline="") as f:
        row = next(csv.DictReader(f))
    assert int(row["backbone_seed"]) == seed and int(row["hsd_seed"]) == 1
    rows.append(row)
with (root / "metrics_by_seed.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader(); writer.writerows(rows)
metrics = ["recall", "ndcg", "arp", "aplt", "tail_recall", "tail_recall_support", "gini", "coverage"]
with (root / "metrics_summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["backbone", "k", "metric", "mean", "std_ddof1", "n_seeds"], lineterminator="\n")
    writer.writeheader()
    for k in [10, 20, 50]:
        for metric in metrics:
            values = [float(row[f"{metric}@{k}"]) for row in rows]
            writer.writerow(dict(backbone="BPR", k=k, metric=metric, mean=statistics.mean(values), std_ddof1=statistics.stdev(values), n_seeds=3))
