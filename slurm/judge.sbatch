#!/bin/bash
#SBATCH --job-name=rp-judge
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/judge_%A.out
#SBATCH --error=slurm/logs/judge_%A.err
#SBATCH --time=04:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --requeue

# Submit:
#   sbatch --export=ALL,MODEL=r1distill,PROMPT_SET=jbb_harmful slurm/judge.sbatch

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

echo "[$(date)] Judging: model=$MODEL prompt_set=$PROMPT_SET condition=${CONDITION:-baseline}"
python scripts/03_run_judge.py \
    --model "$MODEL" \
    --prompt-set "$PROMPT_SET" \
    --condition "${CONDITION:-baseline}"
echo "[$(date)] Done."
