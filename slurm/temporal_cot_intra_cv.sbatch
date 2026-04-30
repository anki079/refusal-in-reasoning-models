#!/bin/bash
#SBATCH --job-name=rp-cot-cv
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/cot_cv_%A.out
#SBATCH --error=slurm/logs/cot_cv_%A.err
#SBATCH --time=00:45:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --requeue

# Two intra_cot variants at R1-Distill's natural last_full layer L22:
#   1. intra_cot at L22 without CV (apples-to-apples vs the existing L19 run)
#   2. intra_cot at L22 with held-out CV split (seed=0) — addresses the
#      methodological concern that the original intra_cot direction was
#      extracted from and evaluated on the same data.
#
# Each variant: replay 132 R1-Distill generations through the model, ~5-10 min
# each on A100. Wall-clock budget 45 min.

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

echo "[$(date)] === intra_cot at L22 (no CV) ==="
python scripts/16_temporal_cot_analysis.py --direction-source intra_cot --layer 22

echo "[$(date)] === intra_cot at L22 with CV holdout (seed=0) ==="
python scripts/16_temporal_cot_analysis.py --direction-source intra_cot --layer 22 --cv-holdout-seed 0

echo "[$(date)] Both runs complete."
ls -lh results/figures/cot_temporal/intra_cot/*L22* results/figures/cot_temporal/intra_cot_cv0/*.png 2>/dev/null
