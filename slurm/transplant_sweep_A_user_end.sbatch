#!/bin/bash
#SBATCH --job-name=rp-transplant-A
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/transplant_A_%A.out
#SBATCH --error=slurm/logs/transplant_A_%A.err
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --requeue

# Configuration A transplant.
# Source = Instruct's user_end + system="" best direction
# (results/Qwen2.5-1.5B-Instruct/best_direction.pt).
# Output: results/transplant/user_end_canonical/<prompt_set>/L<L>_a<alpha>_<sign>_<scale>.json
#
# Submit:
#   sbatch --export=ALL,PROMPT_SET=jbb_harmful slurm/transplant_sweep_A_user_end.sbatch
#   sbatch --export=ALL,PROMPT_SET=xstest_safe slurm/transplant_sweep_A_user_end.sbatch

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

echo "[$(date)] Transplant A (user_end source) on prompt_set=$PROMPT_SET"
python scripts/04_transplant_sweep.py \
    --target r1distill \
    --source-direction results/Qwen2.5-1.5B-Instruct/best_direction.pt \
    --source-tag user_end_canonical \
    --prompt-set "${PROMPT_SET:-jbb_harmful}" \
    --scale-by-norm \
    ${EXTRA_ARGS}
echo "[$(date)] Done."
