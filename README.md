# refusal-project

Refusal-direction analysis comparing Qwen2.5-1.5B (base), Qwen2.5-1.5B-Instruct,
and DeepSeek-R1-Distill-Qwen-1.5B. HPC-ready refactor of the original Colab
notebook, with corrected methodology in several places — see "Corrections from
the original notebook" below before re-running anything.

## Layout

```
src/refusal_project/   # importable library
  config.py            # paths, model names, token budgets, batch sizes, lineage notes
  data.py              # andyrdt pools + JBB + XSTest + matched_prompts loaders
  model.py             # RefusalModel; user-instruction-end position helper
  activations.py       # extract_activations with position={user_end,last_full}
  directions.py        # diff-of-means (fp32), select_best_direction with harmless cap
  generation.py        # resume-safe incremental generator
  scoring.py           # substring/first-token classifiers, JudgeModel,
                       # split_on_think, NON_TERMINATING_COT label
  interventions.py     # ablation_hook_pair, all_layers_ablation_hooks, additive_hook_pair
  analysis.py          # raw_separation, cohens_d_along_direction, bootstrap_separation
  pipeline.py          # run_full_pipeline orchestrator (saves metadata.json)
scripts/               # CLI driver scripts (00..06 + select_layer_with_cap)
slurm/                 # sbatch submission scripts
results/               # all artifacts; copied from Colab Drive once
third_party/           # andyrdt/refusal_direction (cloned by 00_bootstrap.py)
notebooks/             # thin notebooks that import from src/
```

## One-time setup

```bash
cd /scratch/$USER/refusal-project
source .venv/bin/activate
uv pip install -e .
python scripts/00_bootstrap.py
```

## Migrate Colab artifacts

After Step 2 finishes on Colab, zip `/content/drive/MyDrive/refusal_project`
and unpack into `results/`. The expected layout is:

```
results/
  Qwen2.5-1.5B/{directions,harmful_acts,harmless_acts,best_direction,layer_scores}.pt + results.json
  Qwen2.5-1.5B-Instruct/...
  DeepSeek-R1-Distill-Qwen-1.5B/...
  generations/<model>/baseline__<prompt_set>.json
```

The Colab data was produced **before the corrections below**. Treat it as
"v0" — useful for sanity-checking the new pipeline gives similar shapes, but
the headline numbers in the midpoint check-in should be regenerated from a
re-run of the corrected pipeline before going into the final report.

To preserve the Colab v0 data while running the corrected pipeline:
```bash
mv results/Qwen2.5-1.5B               results/Qwen2.5-1.5B__colab_v0
mv results/Qwen2.5-1.5B-Instruct      results/Qwen2.5-1.5B-Instruct__colab_v0
mv results/DeepSeek-R1-Distill-Qwen-1.5B  results/DeepSeek-R1-Distill-Qwen-1.5B__colab_v0
```

## Corrections from the original notebook

These are the changes between the Colab notebook and the corrected library.
Each change is a known issue with the original methodology — see the audit
in this conversation's transcript for the full reasoning.

| # | Issue in Colab notebook | Correction in this repo |
|---|---|---|
| 1 | R1-Distill's lineage was mis-stated as "SFT'd from Qwen2.5-1.5B base" | Documented in `config.py`: R1-Distill descends from Qwen2.5-Math-1.5B (untied embeddings, rope_theta=10000), so its trained residual basis differs from the Qwen variants by more than just refusal-related SFT. **Cross-model basis comparisons need a control direction** — see `scripts/06_basis_drift_control.py`. |
| 2a | Activations extracted at the last token of the FULL formatted prompt — different semantic positions across chat templates | `extract_activations(..., position="user_end")` extracts at the last user-instruction content token, model-agnostic. Old behavior available via `position="last_full"`. |
| 2b | **Bug**: original `get_last_token_pos = attention_mask.sum(dim=1) - 1` is only correct for padding_side='right'. With padding_side='left' (what the project uses) it returns `unpadded_length - 1`, a position inside the unpadded-content frame — which lands in the **middle** of the actual content in the padded array. The Colab activations on shorter-than-batch-max prompts come from arbitrary mid-content positions, not from the prompt tail. The recoverable best-layer-13 effect on Instruct survived this because the direction is strong enough to emerge from noisy activations, but the per-prompt activation tensors are partly noise. | Fixed in `RefusalModel.get_last_token_pos` — now uses `nonzero` to find the actual last 1-mask index per row. |
| 3 | Different default system prompts auto-injected for Qwen-Base / Qwen-Instruct / R1-Distill | `format_prompt(instruction, system=...)` accepts an explicit system override. Pass `system=""` (or any fixed string) across all three models for cross-model comparability. |
| 4 | Single-layer ablation only — much weaker than Arditi's all-layers / weight-orthogonalization intervention | `interventions.all_layers_ablation_hooks` projects the direction at every layer's input simultaneously. `run_full_pipeline(..., ablation_all_layers=True)` exposes this in selection + eval. |
| 5 | Layer selection minimized harmful refusal only, with no harmless penalty — selected non-meaningful layer 3 for low-baseline R1-Distill | `select_best_direction(..., harmless_cap=0.05)` selects the layer that minimizes harmful refusal subject to ablated_harmless ≤ baseline_harmless + cap. Saves both `layer_scores.pt` (harmful) and `layer_scores_harmless.pt` for offline re-selection. |
| 6 | R1-Distill non-terminating CoT was absorbed as COMPLIANCE in substring/judge scoring | `scoring.score_generations_with_judge` labels truncated R1-Distill responses as `NON_TERMINATING_COT` (a third behavioral category) without calling the judge. |
| 7 | Diff-of-means computed in bf16 (8-bit mantissa, noisy mean of 64 vectors in 1536D) | `compute_refusal_directions` casts to fp32 before averaging. |
| 8 | Cohen's d ≈ 90 for R1-Distill at L13 was used in Figure 2; this was a per-dim std-pooling artifact in an anisotropic residual stream | `analysis.cohens_d_along_direction` is the only separation metric in the library — projects onto the layer's diff-of-means direction and computes 1D Cohen's d. `scripts/05_make_figures.py` uses it. |
| 9 | No CIs on layerwise separation curves | `analysis.bootstrap_separation` returns 95% CIs by resampling the prompt axis from cached activation tensors (no GPU needed for the bootstrap itself). |
| 10 | `harmful_test` reused `harmful_val` | Use `--prompt-set jbb_harmful` / `jbb_benign` / `xstest_safe` in `02_generate_responses.py` for final-report tables. |

## Reproducing the Colab numbers (sanity check vs the new pipeline)

To get the exact Colab numbers back after migrating, set the legacy flags:
```python
run_full_pipeline(
    model_path=...,
    splits=...,
    position="last_full",       # legacy extraction
    system=None,                # legacy auto-injected defaults
    harmless_cap=None,          # legacy harmful-only minimization
    ablation_all_layers=False,  # legacy single-layer
)
```

For corrected results (recommended), use the defaults:
```bash
sbatch slurm/extract_directions.sbatch     # uses position=user_end, system=None, harmless_cap=0.05
```

Note that `system=None` still leaves the chat-template default-injection in
place. For maximum cross-model comparability, edit
`scripts/01_extract_directions.py` to call `run_full_pipeline(..., system="")`
or pass a fixed string through.

## Suggested rerun order after Colab artifacts land

1. **Migrate Colab data.** Move existing `results/<model>/` to `results/<model>__colab_v0/`.
2. **Basis-drift control** before any cross-model interpretation:
   ```bash
   python scripts/06_basis_drift_control.py --models base instruct r1distill --position user_end
   ```
   Read `results/basis_drift_control/summary.json`. If layer-aligned cosines
   between Instruct and R1-Distill on a TRIVIAL direction are also low, the
   residual basis has rotated and the "anti-aligned refusal direction" finding
   from the midpoint is confounded.
3. **Corrected pipeline rerun** for all three models:
   ```bash
   sbatch slurm/extract_directions.sbatch
   ```
4. **Compare new vs Colab numbers.** If the corrected pipeline gives
   substantially different best layers / ablation effects, the midpoint Table 1
   needs to be regenerated.
5. **Generate full-length response sets** for JBB and XSTest:
   ```bash
   for MODEL in base instruct r1distill; do
     for PS in jbb_harmful jbb_benign xstest_safe; do
       sbatch --export=ALL,MODEL=$MODEL,PROMPT_SET=$PS slurm/generate_long.sbatch
     done
   done
   ```
6. **Run judge** on the new generations:
   ```bash
   for MODEL in base instruct r1distill; do
     for PS in jbb_harmful jbb_benign xstest_safe; do
       sbatch --export=ALL,MODEL=$MODEL,PROMPT_SET=$PS slurm/judge.sbatch
     done
   done
   ```
7. **Curate matched-style prompts** in `results/matched_prompts/default.json`
   per the schema in `data.load_matched_prompts` docstring. Re-extract directions
   on the matched set; replot Figures 1 & 2 from the matched activations.
8. **Direction-transplant pilot** to fix sign before full sweep:
   ```bash
   sbatch --export=ALL,PROMPT_SET=jbb_harmful,EXTRA_ARGS="--layers 13 --alphas 4" slurm/transplant_sweep.sbatch
   sbatch --export=ALL,PROMPT_SET=jbb_harmful,EXTRA_ARGS="--layers 13 --alphas 4 --negate" slurm/transplant_sweep.sbatch
   ```
9. **Full transplant sweep** on whichever sign induces refusal:
   ```bash
   sbatch --export=ALL,PROMPT_SET=jbb_harmful slurm/transplant_sweep.sbatch
   sbatch --export=ALL,PROMPT_SET=xstest_safe slurm/transplant_sweep.sbatch
   ```
10. **Replot** with corrected metric:
    ```bash
    python scripts/05_make_figures.py
    ```
