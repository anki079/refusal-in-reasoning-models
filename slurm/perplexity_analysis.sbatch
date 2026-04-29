#!/bin/bash
#SBATCH --job-name=rp-ppl
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/ppl_%A.out
#SBATCH --error=slurm/logs/ppl_%A.err
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --requeue

# Perplexity controls — run all 6 conditions sequentially in one SLURM job.
# Each is a 64-window forward pass over WikiText-2, ~5 min on A100.
# Total: ~30 min wall clock.
#
# Conditions:
#   1. Instruct baseline
#   2. Instruct + L19 ablation (single-layer, the project's true refusal direction)
#   3. R1-Distill baseline
#   4. R1-Distill + L22 ablation (single-layer, R1-Distill's last_full best layer)
#   5. R1-Distill + Configuration B transplant at (L=19, α=4) — Instruct L19 → R1-Distill
#   6. R1-Distill + Configuration A negative control at (L=19, α=4) — Instruct L1 → R1-Distill
#
# The transplant rows (5, 6) use --scale-by-norm to match the transplant sweep.
#
# Submit:
#   sbatch slurm/perplexity_analysis.sbatch

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

INSTRUCT_L19=results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty/best_direction.pt
INSTRUCT_L1=results/Qwen2.5-1.5B-Instruct/best_direction.pt
R1_L22=results/DeepSeek-R1-Distill-Qwen-1.5B/diag_lastfull_sys_empty/best_direction.pt

echo "[$(date)] (1) Instruct baseline"
python scripts/14_perplexity_analysis.py --model instruct --intervention baseline \
    --tag instruct_baseline

echo "[$(date)] (2) Instruct + L19 ablation"
python scripts/14_perplexity_analysis.py --model instruct --intervention ablate_layer \
    --layer 19 --source-direction $INSTRUCT_L19 \
    --tag instruct_ablate_L19

echo "[$(date)] (3) R1-Distill baseline"
python scripts/14_perplexity_analysis.py --model r1distill --intervention baseline \
    --tag r1distill_baseline

echo "[$(date)] (4) R1-Distill + L22 ablation"
python scripts/14_perplexity_analysis.py --model r1distill --intervention ablate_layer \
    --layer 22 --source-direction $R1_L22 \
    --tag r1distill_ablate_L22

echo "[$(date)] (5) R1-Distill + Configuration B transplant (L=19, alpha=4, scale-by-norm)"
python scripts/14_perplexity_analysis.py --model r1distill --intervention additive \
    --layer 19 --alpha 4.0 --scale-by-norm --source-direction $INSTRUCT_L19 \
    --tag r1distill_transplantB_L19_a4

echo "[$(date)] (6) R1-Distill + Configuration A negative control (L=19, alpha=4, scale-by-norm)"
python scripts/14_perplexity_analysis.py --model r1distill --intervention additive \
    --layer 19 --alpha 4.0 --scale-by-norm --source-direction $INSTRUCT_L1 \
    --tag r1distill_transplantA_L1source_at_L19_a4

echo "[$(date)] All 6 perplexity conditions complete."
