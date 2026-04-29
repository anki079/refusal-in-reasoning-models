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

# Default invocation (uses canonical generation/judge paths):
#   sbatch --export=ALL,MODEL=r1distill,PROMPT_SET=jbb_harmful slurm/judge.sbatch
#
# Custom-paths invocation (e.g. judge a transplant pilot output):
#   sbatch \
#     --export=ALL,MODEL=r1distill,PROMPT_SET=jbb_harmful,\
#     IN_PATH=results/transplant/last_full_diagnostic/jbb_harmful/L19_a0.25_pos_scaled.json,\
#     OUT_PATH=results/judge_scores/transplant/last_full_diagnostic/jbb_harmful/L19_a0.25_pos_scaled.json \
#     slurm/judge.sbatch
#
# IN_PATH / OUT_PATH override the script's default paths. PROMPT_SET is still
# required because score_generations_with_judge dispatches on whether the model
# is a reasoning model (this is determined by --model) and the prompt-set name
# is used for output messages.

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

# Build optional in/out path args
EXTRA=""
if [ -n "$IN_PATH" ]; then
  EXTRA="$EXTRA --in-path $IN_PATH"
  mkdir -p "$(dirname "${OUT_PATH:-/dev/null}")" 2>/dev/null || true
fi
if [ -n "$OUT_PATH" ]; then
  EXTRA="$EXTRA --out-path $OUT_PATH"
  mkdir -p "$(dirname "$OUT_PATH")"
fi

echo "[$(date)] Judging: model=$MODEL prompt_set=$PROMPT_SET condition=${CONDITION:-baseline}"
[ -n "$IN_PATH" ]  && echo "  in-path:  $IN_PATH"
[ -n "$OUT_PATH" ] && echo "  out-path: $OUT_PATH"

python scripts/03_run_judge.py \
    --model "$MODEL" \
    --prompt-set "$PROMPT_SET" \
    --condition "${CONDITION:-baseline}" \
    $EXTRA
echo "[$(date)] Done."
