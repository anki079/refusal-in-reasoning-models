#!/bin/bash
#SBATCH --job-name=rp-diag
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/diag_%A.out
#SBATCH --error=slurm/logs/diag_%A.err
#SBATCH --time=02:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --requeue

# One-off Instruct extraction with custom flags. No hardcoded --system override
# (unlike extract_directions.sbatch). Use this to vary one extraction
# parameter at a time.
#
# Examples:
#   # last_full position with system="" (recovers Instruct's L19 causally-
#   # effective direction; the canonical user_end pipeline picks L1 with only
#   # a 6 pp ablation drop):
#   sbatch --export=ALL,EXTRA_ARGS="--position last_full --system '' --out-dir results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty" slurm/diagnose_instruct.sbatch
#
#   # user_end position with the Qwen chat template's default system prompt:
#   sbatch --export=ALL,EXTRA_ARGS="--out-dir results/Qwen2.5-1.5B-Instruct/diag_userend_sys_natural" slurm/diagnose_instruct.sbatch
#
#   # last_full position with the natural template default:
#   sbatch --export=ALL,EXTRA_ARGS="--position last_full --out-dir results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_natural" slurm/diagnose_instruct.sbatch

cd /scratch/$USER/refusal-project
source .venv/bin/activate
export HF_HOME=/scratch/$USER/huggingface

echo "[$(date)] Diagnostic Instruct extraction with EXTRA_ARGS=$EXTRA_ARGS"
python scripts/01_extract_directions.py --model instruct $EXTRA_ARGS
echo "[$(date)] Done."
