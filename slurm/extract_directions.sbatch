#!/bin/bash
#SBATCH --job-name=rp-extract
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/extract_%A_%a.out
#SBATCH --error=slurm/logs/extract_%A_%a.err
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
#SBATCH --requeue

# Corrected-pipeline rerun on default pools (Andy Arditi train/val/test).
# Uses --system "" across all three models for cross-model comparability so
# results are directly comparable to the matched-prompt run.
#
# Submit:
#   sbatch slurm/extract_directions.sbatch
#
# To pass extra args (e.g. --ablation-all-layers, --position last_full):
#   sbatch --export=ALL,EXTRA_ARGS="--ablation-all-layers" slurm/extract_directions.sbatch

MODELS=(base instruct r1distill)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

echo "[$(date)] Extracting directions for $MODEL  (system='', corrected pipeline)"
python scripts/01_extract_directions.py --model "$MODEL" --system "" ${EXTRA_ARGS}
echo "[$(date)] Done."
