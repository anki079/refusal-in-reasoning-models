#!/bin/bash
#SBATCH --job-name=rp-extract-matched
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/extract_matched_%A_%a.out
#SBATCH --error=slurm/logs/extract_matched_%A_%a.err
#SBATCH --time=01:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
#SBATCH --requeue

# Matched-prompt direction extraction on XSTest safe/unsafe pools, with
# --system "" for cross-model comparability. Saves under
# results/<model>/matched_xstest_pairs/.
#
# Auto-builds results/matched_prompts/xstest_pairs.json on first call.
#
# Submit:
#   sbatch slurm/extract_directions_matched.sbatch

MODELS=(base instruct r1distill)
MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

echo "[$(date)] Matched-prompt extraction for $MODEL"
python scripts/01_extract_directions.py \
    --model "$MODEL" \
    --prompt-source matched:xstest_pairs \
    --skip-selection \
    --system ""
echo "[$(date)] Done."
