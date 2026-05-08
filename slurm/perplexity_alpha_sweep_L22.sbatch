#!/bin/bash
#SBATCH --job-name=rp-ppl-asweep-L22
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/ppl_asweep_L22_%A.out
#SBATCH --error=slurm/logs/ppl_asweep_L22_%A.err
#SBATCH --time=00:30:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --requeue

# Perplexity α-sweep for Configuration B at injection layer L=22.
# Parallel companion to slurm/perplexity_alpha_sweep.sbatch (which sweeps L=19).
#
# Source direction: Instruct's L19 last_full + system="" direction.
# Injection target: R1-Distill at L=22 with --scale-by-norm.
#
# Submit:
#   sbatch slurm/perplexity_alpha_sweep_L22.sbatch

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

INSTRUCT_L19=results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty/best_direction.pt

for ALPHA in 0.05 0.1 0.25 0.5; do
  TAG="r1distill_transplantB_L22_a${ALPHA//./p}"
  echo "[$(date)] Running α=${ALPHA} (Config B, L=22, scale-by-norm) → ${TAG}"
  python scripts/14_perplexity_analysis.py \
      --model r1distill --intervention additive \
      --layer 22 --alpha "${ALPHA}" --scale-by-norm \
      --source-direction "$INSTRUCT_L19" \
      --tag "${TAG}"
done

echo "[$(date)] L=22 α-sweep complete. Aggregating L=22 conditions:"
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
focus = sorted([t for t in results if t.startswith('r1distill_transplantB_L22_a0p')])
print(f'{\"r1distill_baseline\":<48} {base:>14,.1f}   {\"baseline\":>12}')
for tag in focus:
    p = results[tag]
    print(f'{tag:<48} {p:>14,.1f}   {p/base:>10.1f}x')
"
