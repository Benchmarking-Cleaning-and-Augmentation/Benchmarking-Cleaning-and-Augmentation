#!/usr/bin/env bash
#SBATCH --job-name=lgcn-seeds
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm-%x-%j.out

# LightGCN baseline with several seeds. Each run trains in data/{dataset}_lgcn_s{seed}, a folder of
# symlinks to the dataset's splits, so the dataset's own candidate_indices and lightgcn_base.pt stay
# untouched; the top-k list is saved as results/{dataset}_lgcn_s{seed}_top50.npz.
# Submit from esther/LLMRec:
#   sbatch lgcn_seeds.sbatch "ml1m video_games ml1m_sparse" "1 2 3"
set -euo pipefail

DATASETS=$1
SEEDS=$2

echo "job_id=$SLURM_JOB_ID host=$(hostname) cuda=$CUDA_VISIBLE_DEVICES datasets=$DATASETS seeds=$SEEDS"
nvidia-smi -L

for dataset in $DATASETS; do
    for seed in $SEEDS; do
        dir=data/${dataset}_lgcn_s${seed}
        mkdir -p "$dir"
        for f in train.json val.json test.json train_mat text_feat.npy; do
            ln -sfn "../$dataset/$f" "$dir/$f"
        done
        echo "=== $dataset seed $seed"
        ../.llmrec/bin/python data_preprocess/build_candidates.py --data_dir "$dir" --seed "$seed" --device cuda:0
        ../.llmrec/bin/python eval_topk.py --dataset "${dataset}_lgcn_s${seed}" --lightgcn --runs lightgcn_base
        mv "results/${dataset}_lgcn_s${seed}_lightgcn_base_top50.npz" "results/${dataset}_lgcn_s${seed}_top50.npz"
    done
done
