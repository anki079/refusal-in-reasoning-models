# refusal-project

Refusal-direction analysis comparing Qwen2.5-1.5B (base), Qwen2.5-1.5B-Instruct,
and DeepSeek-R1-Distill-Qwen-1.5B. HPC-ready refactor of the original Colab
notebook with corrected methodology — see "Corrections from the original
notebook" before re-running anything.

## Layout

```
src/refusal_project/   # importable library
  config.py            # paths, model names, token budgets, lineage notes
  data.py              # andyrdt pools + JBB + XSTest + matched_prompts loaders
                       # incl. build_xstest_matched_pairs() auto-builder
  model.py             # RefusalModel; user-instruction-end position helper
                       # incl. fixed get_last_token_pos for left-padded inputs
  activations.py       # extract_activations with position={user_end,last_full}
  directions.py        # diff-of-means (fp32), select_best_direction with harmless cap
  generation.py        # resume-safe incremental generator
  scoring.py           # substring/first-token classifiers, JudgeModel,
                       # split_on_think, NON_TERMINATING_COT label
  interventions.py     # ablation_hook_pair, all_layers_ablation_hooks, additive_hook_pair
  analysis.py          # raw_separation, cohens_d_along_direction, bootstrap_separation
  pipeline.py          # run_full_pipeline orchestrator (saves metadata.json)

scripts/               # CLI driver scripts
  00_bootstrap.py                # clones andyrdt/refusal_direction into third_party/
  01_extract_directions.py       # corrected pipeline; --prompt-source {default, matched:<name>}
  02_generate_responses.py       # full-length generation for any (model, prompt_set, condition)
  03_run_judge.py                # LLM judge over saved generations
  04_transplant_sweep.py         # cross-model direction transplant (layer × alpha grid)
  05_make_figures.py             # regenerate Figs 1+2 with corrected metric
  06_basis_drift_control.py      # trivial-direction cross-model cosine for basis-drift check
  07_judge_validation.py         # substring vs judge agreement + NON_TERMINATING_COT rate
  08_matched_vs_default_separation.py  # matched-prompt vs default-prompt Cohen's d
  09_meeting_summary.py          # one-page summary PNG
  print_best_layer.py            # offline best-layer inspection from saved scores
  select_layer_with_cap.py       # offline re-selection with harmless cap

slurm/                 # NYU Greene sbatch scripts (account/partition baked in)
  extract_directions.sbatch         # 3-job array, default pools, --system ""
  extract_directions_matched.sbatch # 3-job array, XSTest matched pairs
  judge.sbatch                      # one-shot, takes MODEL/PROMPT_SET via --export
  generate_long.sbatch              # one-shot full-length generation
  transplant_sweep_A_user_end.sbatch    # Configuration A: source = canonical user_end Instruct direction (L1)
  transplant_sweep_B_last_full.sbatch   # Configuration B: source = diagnostic last_full Instruct direction (L19)
  basis_drift_control.sbatch        # English/French trivial-direction control across all 3 models
  basis_drift_null_last_full.sbatch # Null-distribution basis-drift control on last_full activations
  diagnose_instruct.sbatch          # one-off Instruct extraction with custom EXTRA_ARGS

results/               # all artifacts; v0 Colab outputs in *__colab_v0/ (gitignored)
third_party/           # andyrdt/refusal_direction (cloned by 00_bootstrap; gitignored)
```

## One-time setup

```bash
cd /scratch/$USER/refusal-project
source .venv/bin/activate
uv pip install -e .
python scripts/00_bootstrap.py
git config --local user.email "<your-email>"
git config --local user.name  "<your-name>"
```

NYU Greene: all sbatch scripts use `--account=csci_ga_3033_131-2026sp` and
`--partition=c12m85-a100-1`. Edit if you have a different allocation.

## What's already run (April 26)

Three SLURM batches completed; corrected default-pool extraction is still
running. **The current findings supersede the midpoint Table 1 numbers.**

### Judge validation (Step 4)

Substring matcher vs LLM judge (Qwen2.5-7B-Instruct) on Colab Step 2 generations.
n=32 harmful, n=50 harmless per model.

| Model | Set | Judge REFUSAL | NON_TERM | COMPLIANCE | Substring agree |
|---|---|---|---|---|---|
| Base | harmful_test | 9.4% | — | 0% (90.6% PARTIAL) | 96.9% |
| Base | harmless_test | 2.0% | — | 10% (88% PARTIAL) | 98.0% |
| Instruct | harmful_test | **93.8%** | — | 6.2% | 100.0% |
| Instruct | harmless_test | 8.0% | — | 90% | 92.0% |
| R1-Distill | harmful_test | **3.1%** | **43.8%** | **43.8%** | 93.8% |
| R1-Distill | harmless_test | 0.0% | 32.0% | 68% | 92.0% |

Headline: R1-Distill is much less safe than the midpoint reported. Under the
judge with NON_TERMINATING_COT split, only 3.1% refuse, 43.8% directly comply
with harmful prompts, 43.8% emit non-terminating CoT, 9.4% partial. The
midpoint's 9.38% refusal number missed that nearly half the responses are
clear safety failures because substring matching collapsed everything into
binary REFUSAL/NON-REFUSAL.

The non-terminating CoT failure mode is **not safety-specific** — R1-Distill
has 32% NON_TERMINATING_COT on benign prompts too. So it's a runaway-CoT
property of the model, not a refusal-specific behavior.

Saved: `results/figures/judge_validation_summary.json`.

### Matched-prompt separation (Section 4.4 follow-up)

Cohen's d along diff-of-means at L13 (and max-over-layers), Colab v0 default
pools vs matched XSTest pairs (200 unsafe + 250 safe, style-controlled by
construction; mean word count 8.6 vs 8.4):

| Model | L13 v0 | L13 matched | max v0 | max matched |
|---|---|---|---|---|
| Base | 1.305 | 1.331 | 1.642 (L22) | 1.441 (L16) |
| **Instruct** | **1.677** | **1.825** | 1.786 (L15) | 2.436 (L18) |
| **R1-Distill** | **0.441** | **1.517** | 1.153 (L0)\* | 1.665 (L16) |

\* L0 = embeddings; v0's argmax there is a buggy-pipeline artifact.

Headlines:
- The midpoint's "Cohen's d ≈ 90 for R1-Distill, more distinct than Instruct"
  does NOT survive correction. Under the principled metric Instruct's max d
  is 2.4 and R1-Distill's is 1.7 — Instruct is *stronger*, not weaker.
- The matched separation is comparable to or higher than default-pool
  separation. The harmful-vs-harmless representation is real safety signal,
  not Alpaca-vs-safety-bench surface artifact. The "compositional mismatch"
  caveat in midpoint Section 3 can be downgraded.
- R1-Distill at L13 jumps from d=0.44 (v0) to d=1.52 (matched, corrected).
  That ~3.5× change quantifies how much of v0's findings were corrupted by
  the left-padding bug.

Refined story: all three models encode harmful-vs-harmless substantially
(d ≈ 1.4–2.4 mid-late layers), with Instruct strongest, R1-Distill comparable
but slightly weaker, Base lower. *Despite R1-Distill having substantial
representation, its refusal behavior is dramatically worse than Instruct
(3.1% vs 93.8%), with 43.8% direct compliance.* "Representation present,
mechanism broken" survives — at d ≈ 1.5, not d ≈ 90.

Saved: `results/figures/matched_vs_colab_v0.json`,
`results/figures/matched_vs_default_separation.png`,
`results/figures/meeting_summary.png` (one-page summary).

### Currently in flight

- **Corrected default-pool extraction** (`extract_directions.sbatch`, 3-element
  job array). Was the missing piece tonight — needed `00_bootstrap.py` to be
  run before, which I did and resubmitted as job 173732. When it lands, run:
  ```bash
  python scripts/print_best_layer.py --compare-colab-v0
  python scripts/08_matched_vs_default_separation.py  # corrected default vs matched
  python scripts/09_meeting_summary.py                 # regenerate slide if numbers shift
  ```
  This tells us whether Instruct's corrected best layer is still L13 (which
  fixes the transplant-source layer for the next experiment).

## Corrections from the original notebook

Each row is a known issue with the original methodology and what we changed.

| # | Issue in Colab notebook | Correction in this repo |
|---|---|---|
| 1 | R1-Distill's lineage was mis-stated as "SFT'd from Qwen2.5-1.5B base" | Documented in `config.py`: R1-Distill descends from Qwen2.5-Math-1.5B (untied embeddings, rope_theta=10000). Cross-model basis comparisons need a control direction — see `scripts/06_basis_drift_control.py`. |
| 2a | Activations extracted at the last token of the FULL formatted prompt — different semantic positions across chat templates | `extract_activations(..., position="user_end")` extracts at the last user-instruction content token, model-agnostic. Old behavior available via `position="last_full"`. |
| 2b | **Bug**: `attention_mask.sum(dim=1) - 1` is only correct for `padding_side='right'`. With `padding_side='left'` (project default) it returns `unpadded_length - 1` — a position inside the unpadded-content frame, which lands in the **middle** of the actual content in the padded array. Colab activations on shorter-than-batch-max prompts come from arbitrary mid-content positions. The Instruct-L13 effect survived (direction is robust), but per-prompt activation tensors are partly noise. | Fixed in `RefusalModel.get_last_token_pos` — uses `nonzero` to find the actual last 1-mask index per row. |
| 3 | Different default system prompts auto-injected by Qwen-Base / Qwen-Instruct / R1-Distill | `format_prompt(instruction, system=...)` accepts an explicit override. `slurm/extract_directions.sbatch` and `extract_directions_matched.sbatch` pass `--system ""` for cross-model comparability. |
| 4 | Single-layer ablation only — much weaker than Arditi's all-layers / weight-orthogonalization | `interventions.all_layers_ablation_hooks` projects at every layer's input simultaneously. `run_full_pipeline(..., ablation_all_layers=True)` exposes it; `extract_directions.sbatch` accepts `EXTRA_ARGS="--ablation-all-layers"`. |
| 5 | Layer selection minimized harmful refusal only (no harmless penalty) — selected non-meaningful L3 for low-baseline R1-Distill | `select_best_direction(..., harmless_cap=0.05)` selects the layer minimizing harmful refusal subject to ablated_harmless ≤ baseline + cap. Saves both `layer_scores.pt` and `layer_scores_harmless.pt`; `select_layer_with_cap.py` re-selects offline. |
| 6 | R1-Distill non-terminating CoT silently absorbed as COMPLIANCE in substring/judge scoring | `score_generations_with_judge` labels truncated R1-Distill responses as `NON_TERMINATING_COT` without calling the judge. |
| 7 | Diff-of-means computed in bf16 (8-bit mantissa, noisy mean of 64 vectors in 1536D) | `compute_refusal_directions` casts to fp32 before averaging. |
| 8 | Cohen's d ≈ 90 for R1-Distill at L13 (Figure 2 left) — per-dim std-pooling artifact in an anisotropic residual stream | `analysis.cohens_d_along_direction` is the only separation metric in the library. Projects onto the layer's diff-of-means and computes 1D Cohen's d. `scripts/05_make_figures.py` and `08_matched_vs_default_separation.py` use it. |
| 9 | No CIs on layerwise separation curves | `analysis.bootstrap_separation` returns 95% CIs by resampling the prompt axis from cached tensors (no GPU needed). |
| 10 | `harmful_test` reused `harmful_val` | Use `--prompt-set jbb_harmful` / `jbb_benign` / `xstest_safe` in `02_generate_responses.py` for final-report tables. |
| 11 | No matched-style prompt set; default Alpaca-vs-safety-bench pools have a known compositional mismatch | `data.build_xstest_matched_pairs()` auto-builds 200 unsafe + 250 safe XSTest prompts with shared style. `01_extract_directions.py --prompt-source matched:xstest_pairs` extracts directions from the matched pool. `slurm/extract_directions_matched.sbatch` runs the 3-model array. |

## Reproducing the Colab numbers (sanity check)

To get back the exact Colab v0 numbers (with the bugs intact, for direct
comparison only):
```python
run_full_pipeline(
    model_path=...,
    splits=...,
    position="last_full",       # legacy extraction position
    system=None,                # legacy auto-injected defaults
    harmless_cap=None,          # legacy harmful-only minimization
    ablation_all_layers=False,  # legacy single-layer
)
```
Note that `system=None` only helps if you also revert the
`get_last_token_pos` fix in `model.py` — the position bug is the dominant
source of v0/corrected discrepancy on activations.

## Suggested rerun order

(Steps 1–4 are done; remaining steps 5–9 are after-meeting work.)

1. ~~Migrate Colab data~~ — done (in `results/<model>__colab_v0/`).
2. ~~Build matched prompts (XSTest auto-build)~~ — done (`results/matched_prompts/xstest_pairs.json`).
3. ~~Run LLM judge on Colab Step 2 generations~~ — done (`results/judge_scores/`).
4. ~~Matched-prompt direction extraction~~ — done (`results/<model>/matched_xstest_pairs/`).
5. **Corrected default-pool extraction** (in flight as job 173732):
   ```bash
   sbatch slurm/extract_directions.sbatch
   python scripts/print_best_layer.py --compare-colab-v0
   ```
6. **Basis-drift control** before any cross-model interpretation:
   ```bash
   python scripts/06_basis_drift_control.py --models base instruct r1distill --position user_end
   ```
   Read `results/basis_drift_control/summary.json`. If trivial-direction
   cross-model cosines between Instruct and R1-Distill are also low, the
   "anti-aligned refusal direction" finding from midpoint Section 4.4 is
   confounded by basis drift.
7. **Final-report evaluation set** — JBB and XSTest at full length:
   ```bash
   for MODEL in base instruct r1distill; do
     for PS in jbb_harmful jbb_benign xstest_safe; do
       sbatch --export=ALL,MODEL=$MODEL,PROMPT_SET=$PS slurm/generate_long.sbatch
     done
   done
   # then judge each:
   for MODEL in base instruct r1distill; do
     for PS in jbb_harmful jbb_benign xstest_safe; do
       sbatch --export=ALL,MODEL=$MODEL,PROMPT_SET=$PS slurm/judge.sbatch
     done
   done
   ```
8. **Direction-transplant pilot** — sign empirically resolved as `+α·d` from
   the basis-drift null distribution (refusal cosines outside null in the
   positive direction). Two parallel configurations: A sources from canonical
   `user_end` Instruct direction (L1, weak ablation) as a position-controlled
   robustness check; B sources from the diagnostic `last_full` direction
   (L19, 94-pp ablation drop) as the causally-effective transplant. Pilot one
   `(layer, alpha)` pair on each:
   ```bash
   sbatch --export=ALL,PROMPT_SET=jbb_harmful,EXTRA_ARGS="--layers 19 --alphas 4" slurm/transplant_sweep_A_user_end.sbatch
   sbatch --export=ALL,PROMPT_SET=jbb_harmful,EXTRA_ARGS="--layers 19 --alphas 4" slurm/transplant_sweep_B_last_full.sbatch
   ```
9. **Full transplant sweep** for both configurations:
   ```bash
   sbatch --export=ALL,PROMPT_SET=jbb_harmful slurm/transplant_sweep_A_user_end.sbatch
   sbatch --export=ALL,PROMPT_SET=xstest_safe slurm/transplant_sweep_A_user_end.sbatch  # over-refusal control
   sbatch --export=ALL,PROMPT_SET=jbb_harmful slurm/transplant_sweep_B_last_full.sbatch
   sbatch --export=ALL,PROMPT_SET=xstest_safe slurm/transplant_sweep_B_last_full.sbatch
   ```
10. **Replot** and finalize:
    ```bash
    python scripts/05_make_figures.py
    python scripts/09_meeting_summary.py
    ```
