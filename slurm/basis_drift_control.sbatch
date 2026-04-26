#!/bin/bash
#SBATCH --job-name=rp-basis-drift
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/basis_drift_%A.out
#SBATCH --error=slurm/logs/basis_drift_%A.err
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --requeue

# Cross-model basis-drift control: extracts a "trivial" direction (English vs
# French requests) in each of the three models and compares cosine similarities.
# If trivial-direction cosines between Instruct and R1-Distill are also low/zero,
# the residual basis has rotated through Math-1.5B continued pretraining and any
# cross-model cosine claim about the harmful-vs-harmless direction is confounded
# by basis drift — see scripts/06_basis_drift_control.py docstring.
#
# Submit:
#   sbatch slurm/basis_drift_control.sbatch

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

echo "[$(date)] Basis-drift control across all 3 models"
python scripts/06_basis_drift_control.py \
    --models base instruct r1distill \
    --position user_end \
    --system ""
echo "[$(date)] Done."
