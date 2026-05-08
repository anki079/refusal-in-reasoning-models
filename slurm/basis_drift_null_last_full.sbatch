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

# Basis-drift null distribution at last_full extraction position, reading
# activations from each model's diag_lastfull_sys_empty/ directory.
#
# Requires that all three models have been extracted at last_full *with*
# selection (not --skip-selection) so each model's diag_lastfull_sys_empty/
# has both activation tensors and a results.json with best_layer.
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

# Aggregate the per-pair JSONs into a single combined JSON.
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
