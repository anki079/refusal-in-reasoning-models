#!/bin/bash
#SBATCH --job-name=rp-transplant-B
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/transplant_B_%A.out
#SBATCH --error=slurm/logs/transplant_B_%A.err
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --requeue

# Configuration B: causally-effective transplant.
# Source = Instruct's diagnostic best direction (last_full + system="").
# That's results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty/best_direction.pt —
# L19 with 94pp ablation drop.
# Output: results/transplant/last_full_diagnostic/<prompt_set>/L<L>_a<alpha>_<sign>_<scale>.json
#
# Same (layer × alpha) grid and same prompt set as Configuration A; the only
# difference is the source direction. Run alongside Configuration A (sbatch
# transplant_sweep_A_user_end.sbatch) for the parallel comparison.
#
# Submit:
#   sbatch --export=ALL,PROMPT_SET=jbb_harmful slurm/transplant_sweep_B_last_full.sbatch
#   sbatch --export=ALL,PROMPT_SET=xstest_safe slurm/transplant_sweep_B_last_full.sbatch

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

echo "[$(date)] Transplant B (last_full diagnostic) on prompt_set=$PROMPT_SET"
python scripts/04_transplant_sweep.py \
    --target r1distill \
    --source-direction results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty/best_direction.pt \
    --source-tag last_full_diagnostic \
    --prompt-set "${PROMPT_SET:-jbb_harmful}" \
    --scale-by-norm \
    ${EXTRA_ARGS}
echo "[$(date)] Done."
