#!/bin/bash
#SBATCH --job-name=rp-ppl-asweep
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/ppl_asweep_%A.out
#SBATCH --error=slurm/logs/ppl_asweep_%A.err
#SBATCH --time=00:30:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --requeue

# Perplexity sweep over the recalibrated α grid for Configuration B (transplant
# Instruct's L19 direction into R1-Distill at L=19 with --scale-by-norm).
# Establishes which α values keep R1-Distill in distribution; baseline R1-Distill
# WikiText perplexity is 61.8.
#
# An earlier perplexity calibration run showed α=4 with scale-by-norm was
# destructive (PPL 100k+), confirming an [1, 2, 4, 8] grid would be too aggressive
# under scale-by-norm. The recalibrated grid [0.05, 0.1, 0.25, 0.5] maps to
# perturbation magnitudes 5–50% of R1-Distill's typical mid-layer residual norm.
#
# Each condition is one forward pass over 64 windows × 512 tokens of WikiText-2,
# ~1 min on A100. Total wall-clock ~5 min for 4 conditions.
#
# Submit:
#   sbatch slurm/perplexity_alpha_sweep.sbatch

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

INSTRUCT_L19=results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty/best_direction.pt

for ALPHA in 0.05 0.1 0.25 0.5; do
  TAG="r1distill_transplantB_L19_a${ALPHA//./p}"
  echo "[$(date)] Running α=${ALPHA} (Config B, L=19, scale-by-norm) → ${TAG}"
  python scripts/14_perplexity_analysis.py \
      --model r1distill --intervention additive \
      --layer 19 --alpha "${ALPHA}" --scale-by-norm \
      --source-direction "$INSTRUCT_L19" \
      --tag "${TAG}"
done

echo "[$(date)] α-sweep complete. Aggregating:"
python -c "
import json, glob
print(f'{\"Condition\":<48} {\"PPL\":>14} {\"x baseline\":>12}')
print('-' * 78)
results = {}
for f in sorted(glob.glob('results/figures/perplexity/*.json')):
    d = json.load(open(f))
    tag = d.get('tag') or f.split('/')[-1].replace('.json','')
    results[tag] = d['perplexity']
base = results.get('r1distill_baseline')
focus = sorted([t for t in results if t.startswith('r1distill_transplantB_L19_a0p')])
print(f'{\"r1distill_baseline\":<48} {base:>14,.1f}   {\"baseline\":>12}')
for tag in focus:
    p = results[tag]
    print(f'{tag:<48} {p:>14,.1f}   {p/base:>10.1f}x')
"
