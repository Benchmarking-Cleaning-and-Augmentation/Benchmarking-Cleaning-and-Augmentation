#!/usr/bin/env bash
#SBATCH --job-name=llard-final
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/llard/slurm-%x-%j.out

# Collect every finished run and write the LaTeX tables. CPU only. Submitted
# with --dependency=afterany on the training arrays, and safe to run by hand
# at any time for a partial table:
#
#   sbatch llard/scripts/finalize.sbatch            (or: bash llard/scripts/finalize.sbatch)
#
# Writes results/<dataset>/all_runs.csv and summary.csv, results/tex/*.tex,
# results/tex/STATUS.md (which runs are missing), and copies the .tex files to
# $PAPER_TABLES when that folder's parent exists.
set -uo pipefail
source llard/scripts/env.sh
DATASETS=(ml1m amazon_video_games amazon_cds_and_vinyl amazon_baby_products)
PAPER_TABLES=${PAPER_TABLES:-/home/bonwoo/DS535_RecSys/DS535-AX512-2026F-Team-8/tables}

for ds in "${DATASETS[@]}"; do
    echo "== collect $ds"
    $PY_REC llard/analysis/collect_results.py --dataset "$ds" | tail -n 30 || echo "no results for $ds"
done
$PY_REC llard/analysis/make_tex_tables.py --out results/tex
if [[ -d $(dirname "$PAPER_TABLES") ]]; then
    mkdir -p "$PAPER_TABLES"
    cp results/tex/head_drop_full.tex results/tex/head_drop_summary.tex results/tex/head_drop_summary.csv results/tex/STATUS.md "$PAPER_TABLES"/
    echo "copied to $PAPER_TABLES"
fi
# Control check: the two cleaning rules should remove edges of the same popularity.
for ds in "${DATASETS[@]}"; do
    a=runs/$ds/llard_head_drop-5pct-BPR-s1 b=runs/$ds/head_random_drop-5pct-BPR-s1
    [[ -f $a/train_edited.csv && -f $b/train_edited.csv ]] && \
        $PY_REC llard/analysis/edge_popularity.py --dataset "$ds" --runs "$a" "$b" | tail -n 4 || true
done
$PY_REC llard/analysis/knowledge_summary.py --datasets "${DATASETS[@]}" --out results/tex/knowledge_summary.md > /dev/null || true
cat results/tex/STATUS.md | head -n 4
echo "[$(date '+%F %T')] finalize done"
