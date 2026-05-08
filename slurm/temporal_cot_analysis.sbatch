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

# Temporal CoT analysis — runs three direction-source variants sequentially
# in one SLURM job. Each replays R1-Distill saved generations through the
# model, captures per-token projection trajectories onto the chosen direction,
# then aggregates and plots.
#
# Direction sources: instruct_l19, r1_l22, intra_cot.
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
