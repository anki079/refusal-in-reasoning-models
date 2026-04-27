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

# Configuration A: position-controlled transplant.
# Source = Instruct's canonical-corrected best direction (user_end + system="").
# That's results/Qwen2.5-1.5B-Instruct/best_direction.pt — currently L1.
# Output: results/transplant/user_end_canonical/<prompt_set>/L<L>_a<alpha>_<sign>_<scale>.json
#
# Same (layer × alpha) grid and same prompt set as Configuration B; the only
# difference is the source direction. Run alongside Configuration B (sbatch
# transplant_sweep_B_last_full.sbatch) for the parallel comparison.
#
# Submit:
#   sbatch --export=ALL,PROMPT_SET=jbb_harmful slurm/transplant_sweep_A_user_end.sbatch
#   sbatch --export=ALL,PROMPT_SET=xstest_safe slurm/transplant_sweep_A_user_end.sbatch

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

echo "[$(date)] Transplant A (user_end canonical) on prompt_set=$PROMPT_SET"
python scripts/04_transplant_sweep.py \
    --target r1distill \
    --source-direction results/Qwen2.5-1.5B-Instruct/best_direction.pt \
    --source-tag user_end_canonical \
    --prompt-set "${PROMPT_SET:-jbb_harmful}" \
    --scale-by-norm \
    ${EXTRA_ARGS}
echo "[$(date)] Done."
