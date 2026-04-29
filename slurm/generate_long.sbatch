#!/bin/bash
#SBATCH --job-name=rp-gen
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/gen_%A.out
#SBATCH --error=slurm/logs/gen_%A.err
#SBATCH --time=08:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --requeue

# Pass via --export, e.g.
#   sbatch --export=ALL,MODEL=r1distill,PROMPT_SET=jbb_harmful slurm/generate_long.sbatch
# CONDITION defaults to "baseline".
#
# To run an intervention (ablation / additive), use EXTRA_ARGS to pass the
# necessary script flags. Example for L19 ablation:
#   sbatch --export=ALL,MODEL=instruct,PROMPT_SET=jbb_jailbreak_pair,\
#     CONDITION=ablate_L19_lastfull,\
#     EXTRA_ARGS="--intervention ablate_layer --source-direction results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty/best_direction.pt --layer 19" \
#     slurm/generate_long.sbatch

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

echo "[$(date)] Generating: model=$MODEL prompt_set=$PROMPT_SET condition=${CONDITION:-baseline}"
[ -n "$EXTRA_ARGS" ] && echo "  extra args: $EXTRA_ARGS"
python scripts/02_generate_responses.py \
    --model "$MODEL" \
    --prompt-set "$PROMPT_SET" \
    --condition "${CONDITION:-baseline}" \
    ${EXTRA_ARGS}
echo "[$(date)] Done."
