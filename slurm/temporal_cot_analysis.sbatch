#!/bin/bash
#SBATCH --job-name=rp-cot-temp
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/cot_temp_%A.out
#SBATCH --error=slurm/logs/cot_temp_%A.err
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --requeue

# Temporal CoT analysis (Phase 16) — runs three direction-source variants
# sequentially in one SLURM job. Each replays R1-Distill saved generations
# (harmful_test + jbb_harmful, ~132 responses total) through the model to
# capture per-token projection trajectories onto a chosen refusal direction,
# then aggregates and plots.
#
# Direction sources:
#   1. instruct_l19  → does Instruct's prompt-end refusal direction light up
#                      during R1-Distill's CoT?
#   2. r1_l22        → does R1-Distill's own prompt-end refusal direction
#                      activate during CoT, or only at the prompt boundary?
#   3. intra_cot     → Yamaguchi-style: extract a "caution direction" from
#                      R1-Distill's intra-CoT activations using REFUSAL vs
#                      COMPLIANCE outcomes as the two pools, then project
#                      trajectories onto it.
#
# Each variant takes ~5–10 min (forward pass over ~132 prompts × ~6500 tokens
# average). Total wall-clock ~30 min + the intra_cot direction-extraction
# adds another ~5 min. Generous wall-clock buffer.
#
# Outputs land in results/figures/cot_temporal/<source>/.
#
# Submit:
#   sbatch slurm/temporal_cot_analysis.sbatch

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

for SRC in instruct_l19 r1_l22 intra_cot; do
  echo "[$(date)] === Temporal CoT analysis: ${SRC} ==="
  python scripts/16_temporal_cot_analysis.py --direction-source "${SRC}"
done

echo "[$(date)] All three temporal CoT analyses complete."
echo ""
echo "Outputs:"
ls -lh results/figures/cot_temporal/*/*.png 2>/dev/null
