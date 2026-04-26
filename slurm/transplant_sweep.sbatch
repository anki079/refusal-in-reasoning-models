#!/bin/bash
#SBATCH --job-name=rp-transplant
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/transplant_%A.out
#SBATCH --error=slurm/logs/transplant_%A.err
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --requeue

# Default sweep: Instruct's L13 direction transplanted into R1-Distill across
# layers {5,10,13,17,20} x alphas {1,2,4,8}, scaled by per-batch activation norm
# at injection layer (because R1-Distill residual norms are ~10x Instruct's).
#
# Run a small pilot first with --layers 13 --alphas 4 to fix the sign of the
# injection (the cosine analysis suggests it may need --negate). Submit:
#   sbatch --export=ALL,PROMPT_SET=jbb_harmful slurm/transplant_sweep.sbatch

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

echo "[$(date)] Transplant sweep: prompt_set=$PROMPT_SET"
python scripts/04_transplant_sweep.py \
    --target r1distill \
    --source-direction results/Qwen2.5-1.5B-Instruct/best_direction.pt \
    --source-tag instruct_L13 \
    --prompt-set "${PROMPT_SET:-jbb_harmful}" \
    --scale-by-norm \
    ${EXTRA_ARGS}
echo "[$(date)] Done."
