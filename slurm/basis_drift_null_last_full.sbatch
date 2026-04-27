#!/bin/bash
#SBATCH --job-name=rp-basis-drift-lf
#SBATCH --account=csci_ga_3033_131-2026sp
#SBATCH --partition=c12m85-a100-1
#SBATCH --output=slurm/logs/basis_drift_lf_%A.out
#SBATCH --error=slurm/logs/basis_drift_lf_%A.err
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2
#SBATCH --requeue

# Basis-drift null distribution at last_full extraction position. Same protocol
# as the canonical (user_end) basis-drift control already run, but reading
# activations from each model's diag_lastfull_sys_empty/ directory instead of
# the canonical results/<model>/.
#
# PREREQUISITE: All three models must have been extracted at last_full WITH
# selection (not --skip-selection) so each model's diag_lastfull_sys_empty/
# has both activation tensors and a results.json with best_layer.
#   - Instruct: already done (diag from earlier)
#   - R1-Distill: re-run submitted as job array task 174277_2
#   - Base:      re-run submitted as job array task 174278_0
# Wait for both to complete before submitting this job.
#
# This script doesn't strictly need a GPU — script 11 is offline matrix work —
# but the partition is GPU-typed; reserves a small CPU/RAM allocation only.
#
# Submit:
#   sbatch slurm/basis_drift_null_last_full.sbatch

cd /scratch/$USER/refusal-project
source .venv/bin/activate

echo "[$(date)] Basis-drift null at last_full extraction position"
python scripts/11_basis_drift_null.py \
    --model-a-dir results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty \
    --model-b-dir results/DeepSeek-R1-Distill-Qwen-1.5B/diag_lastfull_sys_empty \
    --n-partitions 50 \
    --tag instruct_vs_r1distill_lastfull \
    --out-dir results/basis_drift_null

python scripts/11_basis_drift_null.py \
    --model-a-dir results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty \
    --model-b-dir results/Qwen2.5-1.5B/diag_lastfull_sys_empty \
    --n-partitions 50 \
    --tag instruct_vs_base_lastfull \
    --out-dir results/basis_drift_null

python scripts/11_basis_drift_null.py \
    --model-a-dir results/DeepSeek-R1-Distill-Qwen-1.5B/diag_lastfull_sys_empty \
    --model-b-dir results/Qwen2.5-1.5B/diag_lastfull_sys_empty \
    --n-partitions 50 \
    --tag r1distill_vs_base_lastfull \
    --out-dir results/basis_drift_null

# Aggregate into a single JSON for easy reading. The per-pair JSONs already
# exist; this just concatenates them for the final-report writeup.
python -c "
import json
from pathlib import Path
out = Path('results/figures/basis_drift_control_last_full.json')
out.parent.mkdir(parents=True, exist_ok=True)
results = []
for tag in ['instruct_vs_r1distill_lastfull', 'instruct_vs_base_lastfull', 'r1distill_vs_base_lastfull']:
    # The script writes <model_a>_vs_<model_b>_<tag>.json in the out-dir
    matches = list(Path('results/basis_drift_null').glob(f'*{tag}.json'))
    if matches:
        results.append(json.load(open(matches[-1])))
json.dump(results, open(out, 'w'), indent=2)
print(f'Wrote {out}')
"
echo "[$(date)] Done."
