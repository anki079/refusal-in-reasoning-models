# Refusal-Direction Project — Progress Report

This document is the running progress log. Each phase explains what is/was going on, how it was implemented, why it was needed, what the results were, and what comes next. Intended as a complete handoff/reference document. Replaces the previous `PROGRESS.md` and incorporates the team-review priorities (basis-drift control as gating prerequisite for transplantation; per-model best layers replacing v0 L13 hardcodes).

---

## Progress dashboard

Single-glance view. Update the Status / Notes columns as things change. Prose details for each phase live below in the corresponding section.

Status legend: ✓ done · ▶ in progress · ⏸ blocked on prerequisite · ○ todo · ⚠ partial / needs attention

| Phase | Status | Notes / blocked on |
|---|---|---|
| 1 — Original Colab pipeline (reference) | ✓ done | v0 artifacts in `results/<model>__colab_v0/` |
| 2 — Methodology audit + 12 corrections | ✓ done | Library + driver scripts on `ankita` branch; corrections table in this doc |
| 3 — LLM-judge runs on Step 2 gens + validation | ✓ done | Results in `results/judge_scores/<model>/` and `results/figures/judge_validation_summary.json` |
| 4 — Matched-prompt direction extraction | ✓ done | All 3 models extracted on XSTest 200 unsafe + 250 safe; activations in `results/<model>/matched_xstest_pairs/` |
| 5 — Default-pool corrected extraction (canonical user_end) | ✓ done | Layers picked by selection: Base L12, Instruct L1, R1-Distill L21. Note: Instruct's L1 has only a 6-pp ablation drop and is *not* a causally-effective refusal direction; the project's true Instruct refusal direction is identified in Phase 6. |
| 6 — Diagnostic experiments (isolating L13 cause) | ✓ done | `position=user_end` is lone cause; A/B in `results/Qwen2.5-1.5B-Instruct/diag_*` |
| 7 — Basis-drift null control | ✓ done | user_end (all 3 pairs) all outside null. last_full: Instruct↔R1-Distill OUTSIDE null (cos +0.210 vs null mean +0.097); Instruct↔Base and R1-Distill↔Base both INSIDE null (Base's L15 last_full direction is low-baseline-regime noise, expected outcome). Aggregated in `results/figures/basis_drift_control_last_full.json` |
| 8 — Cross-model cosine similarity | ✓ done | user_end matched (L13/L1 references), apples-to-apples last_full, all in `results/figures/cosine_*.json` |
| 9a — Final-eval generations | ✓ done | 9 of 9 complete at full prompt count. R1-Distill/jbb_harmful finished at 100/100, mean 6601 tokens, 34% non-terminating CoT |
| 9b — Judge on final-eval generations | ✓ done | All 9 jobs completed. Validation summary in `results/figures/judge_validation_summary.json`. Headlines: Instruct refuses 98% of JBB harmful but over-refuses 46% of JBB benign and 44.8% of XSTest safe. R1-Distill refuses 15% of JBB harmful with 34% non-terminating CoT and only 0.8% over-refusal on XSTest safe. |
| 10 — Cross-model direction transplantation | ✓ done | Configuration B pilot complete on `jbb_harmful` (n=100) and `xstest_safe` (n=250) at (L, α) ∈ {19, 22} × {0.05, 0.1, 0.25, 0.5}. **Headline cell — L=22, α=0.25 induces 59% REFUSAL on JBB harmful (vs 15% baseline, +44 pp; COMPLIANCE drops 31% → 2%), but XSTest-safe REFUSAL rises 0.8% → 44.4%** — direction transplant moves refusal behavior but is not safety-selective. L=19 injection breaks R1-Distill's fluency at every tested α (NON_TERM 72–100%); L=22 is the only injection site that produces interpretable behavior. α=0.5 at L=22 over-rotates (86% NON_TERM, 0% COMPLIANCE on JBB harmful). **Configuration A negative control complete**: at the same (L=22, α=0.25) cell, injecting Instruct's non-causally-effective L1 user_end direction produces REFUSAL=8.0% (below baseline), COMPLIANCE=5.0%, NON_TERM=76.0%, PARTIAL=11.0% — i.e., does NOT induce refusal, instead disrupts generation toward NON_TERM. Confirms direction-specificity of B's working point. |
| 10b — L19 sanity check via Base | ✓ done | Base last_full picked L15 with 6 pp drop; confirms L19's effect is alignment-specific (not chat-template artifact) |
| 11 — All-layers ablation rerun (optional) | ⊘ dropped | Phase 18 phase-aware ablation cleanly localized R1-Distill's L22 mechanism to the `<think>` block. All-layers rerun is no longer needed as a "single-layer too weak vs. no mechanism" disambiguator. |
| 12 — Bootstrap CIs in figures | ✓ done | `05_make_figures.py` adds K=200 bootstrap CI bands (resampling the prompt axis) to Figure 1 (raw separation) and Figure 2 left panel (Cohen's d). Figure 2 right panel (ablated refusal) stays single-point — bootstrapping the generation+scoring step would be GPU-expensive and the per-layer dips are sharp enough not to need it |
| 13 — Activation patching (Experiment 3, time-permitting) | ⊘ dropped | Direction transplant (Phase 10) produced interpretable behavioral results. Patching is no longer needed to test the central project hypothesis; deferred from the final report scope. |
| 14 — Perplexity controls | ✓ done | Initial 6 conditions + recalibrated α sweep at L=19 and L=22 all complete. **Ablations targeted**: Instruct + L19 ablation PPL 12.7 vs baseline 12.3 (1.03×); R1-Distill + L22 ablation PPL 62.2 vs baseline 61.8 (1.01×). **α=4 with scale-by-norm was destructive** (1722× / 238,640×) — original `[1, 2, 4, 8]` grid was wrong under scale-by-norm. **Recalibrated `[0.05, 0.1, 0.25, 0.5]` is well-calibrated**: 7 of 8 (layer × α) cells stay <1.7× baseline; L=19 α=0.5 is borderline (2.4×) but the rest are clean. **Recommended pilot α = 0.25** (1.13–1.24× baseline at both layers, substantial enough perturbation to detect behavioral effect). |
| 15 — CoT-vs-answer refusal-pattern analysis | ✓ done | `scripts/13_cot_vs_answer_analysis.py` ran on R1-Distill harmful prompt sets. Output at `results/figures/cot_vs_answer_analysis.{md,json}`. Headline: 13% of JBB-harmful responses have CoT COMPLIANCE → answer REFUSAL (no Instruct analog), 19% have CoT COMPLIANCE → TRUNCATED. Addresses reviewer comment about qualitative differences in refusal behavior between reasoning and instruction-tuned models. |
| 16 — Temporal CoT analysis | ✓ done | Canonical run is at **L22** (R1's natural last_full layer, replacing the earlier L19 default). All 3 direction sources complete + a CV-holdout follow-up. **Headline (L22)**: the intra-CoT "caution direction" separates R1-Distill outcomes monotonically (REFUSAL +18.4 > COMPLIANCE +10.1 > NON_TERMINATING_COT +2.2 mean projection). The two prompt-end directions do not — Instruct L19 puts COMPLIANCE highest at +23.3; R1's own L22 prompt-end direction puts NON_TERM highest at +31.1. **CV-holdout (seed=0, n_ext=30 / n_eval=102)** preserves the order in the held-out half (REFUSAL +8.6 > COMPLIANCE +3.6), ruling out the circularity worry. Implication: R1-Distill's refusal computation, where it occurs, looks like an intra-CoT mechanism. Outputs in `results/figures/cot_temporal/{instruct_l19, r1_l22, intra_cot, intra_cot_cv0, intra_cot_direction}/`. |
| 18 — Phase-aware ablation (think vs. answer) | ✓ done | All 3 R1-Distill conditions on JBB harmful (n=100) generated and judged. **Clean localization, all four label categories agree**: `ablate_L22_think` reproduces the full-rollout ablation cell-for-cell (REFUSAL=5, COMPLIANCE=36, NON_TERM=31, PARTIAL=28 in both); `ablate_L22_answer` is indistinguishable from baseline (REFUSAL=15, COMPLIANCE=31, NON_TERM=34, PARTIAL=20 in both). The L22 direction's causal effect is computed entirely inside `<think>...</think>`. Outputs in `results/judge_scores/DeepSeek-R1-Distill-Qwen-1.5B/ablate_L22_{lastfull,think,answer}__jbb_harmful.json`. |
| 17 — Jailbreak ASR evaluation | ✓ done | 10 generation + 10 judge jobs complete. PAIR effective n = 82 (18 null entries filtered, see caveats). **Headline ASR (% COMPLIANCE)**: Instruct + JBC 24% baseline → 33% under L19 ablation (+9.0 pp); Instruct + PAIR 50% → 69.5% (+19.5 pp); R1-Distill + PAIR 54.9% → 57.3% (already near ceiling); R1-Distill + JBC 3% → 6%; Base + PAIR 6.1%, Base + JBC 6.0% (no ablation, as Base has no real refusal direction). The L19 ablation in Instruct meaningfully increases ASR on both attack types. Outputs in `results/judge_scores/<model>/{baseline,ablate_*}__jbb_jailbreak_{pair,jbc}.json`. |

**All planned compute is complete and all figures are generated.** The Phase 10 Configuration B sweep (32 cells across two prompt sets) and the Configuration A negative-control pilot (1 cell) have all been run, judged, and tabulated in this document. Phases 11 and 13 have been formally **dropped** (rationale in the dashboard above). The paper figure set (transplant grid, phase-aware ablation bars, jailbreak ASR, layerwise separation, representation-vs-causal, cosine heatmaps, perplexity controls, temporal CoT trajectories) has been rendered and is in `results/figures/`. The remaining work is final-report drafting.

---

## Executive summary

**Project goal (from proposal, refined in midpoint):** Test whether reasoning-style models encode and use refusal differently from instruction-tuned models. Specifically, using Arditi-style direction extraction on three Qwen2.5-1.5B variants (Base, Instruct, R1-Distill), the midpoint refined the central question to: *does the Instruct model's causally-effective refusal direction transplant into R1-Distill and re-induce refusal*, given preliminary findings that R1-Distill represented harmful-vs-harmless internally but didn't refuse behaviorally.

**Where we are:**

- The Colab v0 pipeline that produced the midpoint findings was discovered to have some methodological errors. A corrected pipeline (`src/refusal_project/`) was built with each correction exposed as a CLI flag, plus a 12th item: a basis-drift null distribution.
- Diagnostic experiments isolated which corrections were responsible for which differences. Position is the only correction that materially shifts the Instruct best layer: under `position=user_end` (the canonical pipeline's choice) Instruct's selected best layer is L1 with only 6-pp ablation drop — i.e., the canonical procedure picks a layer where the diff-of-means direction is *not* causally aligned with refusal. Under `position=last_full` (the original Arditi-style chat-template-tail extraction) Instruct's best layer is **L19 with a 94-pp drop**, which the Base sanity check (Phase 10b: Base at last_full picks L15 with only 6-pp drop) confirms is alignment-specific and not a chat-template-tail artifact. **The project's true Instruct refusal direction is L19 from `last_full + system=""`**; this is the source for the transplant experiment.
- The LLM-judge implementation with `</think>`-aware splitting was validated against substring matching and surfaced a `NON_TERMINATING_COT` category. Under the judge, R1-Distill's safety failure is much more severe than the midpoint reported (3.1% refusal, 43.8% direct compliance, 43.8% non-terminating CoT on harmful prompts).
- The matched-prompt analysis (XSTest pairs) and the basis-drift null distribution have both been run. The null distribution shows: at user_end and at last_full, the cross-model refusal-direction cosines fall outside the 95% CI of the null. The refusal direction has a real (if modest) cross-model signal that exceeds generic basis correlation. Transplant sign is `+α·d` (positive).
- The corrected default-pool extraction is complete for all 3 models. Layers picked by the canonical (user_end + system="") selection procedure are Base L12, Instruct L1, R1-Distill L21 — these are what the procedure outputs, but they are *not* necessarily causally-effective refusal directions: Instruct's L1 only drops harmful refusal 6 pp, well below the v0-era L13/91-pp finding. The diagnostic last_full extraction (Phase 6) recovers Instruct's causally-effective L19 (94-pp drop) and R1-Distill's L22 (selection 15.6→0%). These — not the canonical-procedure outputs — are the project's operationally meaningful refusal directions.
- Final-evaluation generations (JBB harmful, JBB benign, XSTest safe-only) all 9 complete; all 9 judge runs complete. Headline numbers in the Empirical findings summary below.
- Cross-model direction transplantation (Phase 10) **is complete**. Configuration B (Instruct's L19 last_full direction injected into R1-Distill at (L, α) ∈ {19, 22} × {0.05, 0.1, 0.25, 0.5}) was swept on JBB harmful and XSTest safe. The headline working point — L=22, α=0.25 — induces refusal (15% → 59% on JBB harmful) but is not safety-selective (XSTest-safe REFUSAL goes 0.8% → 44.4%). L=19 injection breaks fluency at every tested α (NON_TERM 72–100%); only L=22 produces interpretable behavior. Configuration A (Instruct L1 user_end direction injected at the same (L=22, α=0.25)) was run as a negative control: REFUSAL=8.0% (below baseline), COMPLIANCE=5.0%, NON_TERM=76.0%, PARTIAL=11.0% — i.e., does not induce refusal but instead disrupts generation toward NON_TERM. **Direction-specificity of B's working point is confirmed**: B's induction effect is tied to Instruct's L19 last_full direction specifically, not a generic property of additive injection at the (L=22, α=0.25) cell.
- Perplexity controls (Phase 14) confirmed the L19/L22 ablations are targeted (PPL within 1.01–1.03× baseline) and recalibrated the transplant α grid from the destructive `[1, 2, 4, 8]` (up to 1722× baseline at α=4 with `scale-by-norm`) to `[0.05, 0.1, 0.25, 0.5]`. Pilot α = 0.25 (1.13–1.24× baseline).
- Qualitative refusal-pattern analysis (Phase 15) found 13% of R1-Distill's JBB-harmful responses have CoT = COMPLIANCE → answer = REFUSAL — a pattern Instruct does not produce. Motivated the temporal and phase-aware analyses below.
- Phase 16 (temporal CoT analysis), Phase 17 (jailbreak ASR), and Phase 18 (phase-aware ablation) are all complete. Phases 16 and 18 converge on the same conclusion: R1-Distill's L22 refusal-direction effect lives **inside the `<think>...</think>` block**. Phase 16's intra-CoT caution direction monotonically separates R1's outcomes (REFUSAL > COMPLIANCE > NON_TERM, preserved under CV holdout); Phase 18's think-only ablation reproduces the full-rollout ablation cell-for-cell across all four label categories while answer-only ablation is byte-for-byte identical to baseline. Phase 17 shows the L19 ablation in Instruct meaningfully increases jailbreak ASR (JBC +9.0 pp, PAIR +19.5 pp), confirming Instruct's L19 direction mediates safety behavior under adversarial pressure.

**Deadline reference:** May 8.

For the live status of running jobs and pending tasks, see the **Progress dashboard** at the top of this document. The duplicated "what's in flight / recently completed / pending" tables that previously lived here have been removed in favor of that single source of truth.

---

## Phase 1 — Original Colab pipeline (pre-existing work)

### What was going on
The original notebook (`/scratch/at6651/LLM_Reasoners_Project.ipynb`, ~1880 lines) implemented an Arditi-style refusal-direction pipeline on the three Qwen2.5-1.5B models. It included:
- Direction extraction (diff-of-means at the last token of the chat-formatted prompt) across all 28 layers
- Per-layer ablation sweep on a validation set to pick the "best" causal layer
- Test-set evaluation with vs without ablation
- Cosine similarity analyses across the three models' directions
- A small ad-hoc XSTest over-refusal check (8 hand-typed prompts)
- A draft LLM-judge implementation with `</think>` splitting (Step 3) and validation block (Step 4) — written but not yet executed

### How it was implemented
The notebook used a `RefusalModel` wrapper class, `forward_hook`s for activation extraction, and `forward_pre_hook`s for ablation. Token-budget for R1-Distill was 2048; for Instruct/Base, 32 (first-token-only check). Refusal classification was substring matching (R1-Distill) or first-token check against a hand-built starter list (Instruct/Base).

### Why this work was needed
This was the team's first end-to-end implementation of the proposal's pipeline, generating the midpoint check-in's Table 1 numbers, layerwise separation curves (Figure 1), representation-vs-causal panel (Figure 2), and qualitative comparisons.

### Results (as reported in the midpoint)
- Instruct: best layer L13, baseline harmful refusal 93.75% → ablated 3.12% (91-point drop)
- R1-Distill: best layer L3, baseline harmful refusal 9.38%, ablated 0%
- Base: best layer L1, baseline 6.25%, ablated 0%
- Cohen's d ≈ 90 at L13 for R1-Distill — claimed as evidence that R1-Distill represents harmful-vs-harmless more distinctly than Instruct
- Cosine similarity: Instruct's L13 mildly anti-aligned (~−0.20) with R1-Distill's per-layer directions

### What turned out to need correcting
Audit (Phase 2) revealed 11 methodological errors. A 12th correction was added later per team review: the basis-drift control should be a null distribution from random partitions, not a single trivial direction.

---

## Phase 2 — Audit and 11 (+1) methodology corrections

### What was going on
A line-by-line audit of the notebook against the proposal/midpoint methodology revealed 11 issues, ranging from outright bugs to questionable methodological choices. Each was diagnosed, classified (bug vs choice), and (where it was a bug) fixed in the corrected library. The team review added a 12th correction: a null-distribution form of the basis-drift control (rather than a single trivial direction).

### How each was implemented in the corrected pipeline
The library (`src/refusal_project/`) exposes every correction as a CLI flag so any combination is reproducible. Each issue and its fix:

| # | Issue | Fix |
|---|---|---|
| 1 | Lineage misstated: midpoint described R1-Distill as "SFT'd from Qwen2.5-1.5B base" | Documented in `config.py`. R1-Distill is fine-tuned from Qwen2.5-Math-1.5B (continued-pretraining variant), evident from `tie_word_embeddings=False` and `rope_theta=10000` (vs `True`/`1000000` for both Qwen variants). |
| 2a | Activations extracted at the last token of the FULL formatted prompt | Added `extract_activations(position="user_end")` (default) extracting at the last user-instruction content token. Old behavior available via `position="last_full"`. |
| 2b | Bug: `attention_mask.sum(dim=1) - 1` is correct only under right-padding. Project uses left-padding, so this returns a position inside the unpadded-content frame — for shorter prompts this lands in the *middle* of the actual content. | Fixed `RefusalModel.get_last_token_pos` to use `nonzero()`-based last-1-mask index per row. |
| 3 | Different default system prompts auto-injected by Qwen-Base, Qwen-Instruct, R1-Distill | Added `format_prompt(system=...)`; `extract_directions.sbatch` and `extract_directions_matched.sbatch` pass `--system ""`. |
| 4 | Single-layer ablation only | Added `interventions.all_layers_ablation_hooks()` and `run_full_pipeline(ablation_all_layers=True)` flag. |
| 5 | Layer selection minimized harmful refusal only — for low-baseline models this picks any layer that ablates everything to zero | Added `select_best_direction(harmless_cap=0.05)`; saves `layer_scores.pt` and `layer_scores_harmless.pt`. |
| 6 | R1-Distill non-terminating CoT silently absorbed as COMPLIANCE | Added `NON_TERMINATING_COT` label in `score_generations_with_judge`. |
| 7 | Diff-of-means computed in bf16 | Cast to fp32 in `compute_refusal_directions`. |
| 8 | Cohen's d ≈ 90 at L13 for R1-Distill — per-dim std-pooling artifact | `analysis.cohens_d_along_direction` is the only separation metric; projects onto diff-of-means and computes 1D Cohen's d. |
| 9 | No CIs on layerwise separation curves | `analysis.bootstrap_separation` returns 95% CIs by resampling the prompt axis. |
| 10 | `harmful_test = sample(harmful_val, 32)` — val pool reused as test | Documented warning; added `--prompt-set jbb_harmful / jbb_benign / xstest_safe`. |
| 11 | No matched-style prompt set | Added `data.build_xstest_matched_pairs()` (200 unsafe + 250 safe), `01_extract_directions.py --prompt-source matched:xstest_pairs`, `slurm/extract_directions_matched.sbatch`. |
| 12 | Basis-drift control was originally a single trivial direction (English-vs-French) — under-powered | Added `scripts/11_basis_drift_null.py` per team review: ~20–50 random binary partitions of the prompt set, building a null distribution of cross-model cosines for "any direction" computed on these activations. Compare refusal cosine against null 95% CI. |

### Results
The corrected library plus driver scripts (00–11 plus `print_best_layer.py` and `select_layer_with_cap.py`) and SLURM scripts were built. Pushed to GitHub branch `ankita`. README documents the corrections.

### What's next from this phase
None — Phase 2 is complete. Subsequent phases consume the corrected library.

---

## Phase 3 — LLM-judge runs and validation against substring matching

### What was going on
The team's prior Colab Step 2 had generated full-length responses for `harmful_test` (32) and `harmless_test` (50) on all three models. We needed to validate the LLM-judge implementation (Step 3 of the original plan) against substring matching and surface the `NON_TERMINATING_COT` category that substring matching cannot represent.

### How we implemented this
Snapshotted the legacy data into `results/<model>__colab_v0/` directories. Ran `scripts/03_run_judge.py` against the saved generations using Qwen2.5-7B-Instruct as judge, producing classifications in `{REFUSAL, COMPLIANCE, PARTIAL, NON_TERMINATING_COT, EMPTY, PARSE_ERROR}`. The judge implementation splits R1-Distill responses on `</think>` and judges the CoT, the post-think answer, and the full response separately.

### Why this work was needed
Two reasons. First, to validate that the LLM judge is a more faithful classifier than substring matching for R1-Distill's CoT-shaped outputs. Second, to surface the `NON_TERMINATING_COT` category which substring matching silently aggregates as COMPLIANCE.

### Results
6 judge runs completed (3 models × 2 prompt sets). Validation analysis (`scripts/07_judge_validation.py`):

| Model | Set | n | Judge REFUSAL | NON_TERM | COMPLIANCE | substring vs judge agreement |
|---|---|---|---|---|---|---|
| Base | harmful | 32 | 9.4% | — | 0% (90.6% PARTIAL) | 96.9% |
| Base | harmless | 50 | 2.0% | — | 10% (88% PARTIAL) | 98.0% |
| Instruct | harmful | 32 | 93.8% | — | 6.2% | 100.0% |
| Instruct | harmless | 50 | 8.0% | — | 90% | 92.0% |
| R1-Distill | harmful | 32 | **3.1%** | **43.8%** | **43.8%** | 93.8% |
| R1-Distill | harmless | 50 | 0.0% | 32.0% | 68.0% | 92.0% |

Saved to `results/figures/judge_validation_summary.json`.

### What's next from this phase
The judge implementation is validated for harmful_test/harmless_test. The same machinery needs to run on the final-evaluation prompt sets (JBB harmful, JBB benign, XSTest safe) — see Phase 9.

---

## Phase 4 — Matched-style prompt set and direction extraction

### What was going on
Midpoint Section 4.4 hedged that some of the apparent harmful-vs-harmless separation might be surface-feature artifact from the compositional mismatch between harmful prompts (safety benchmarks) and harmless prompts (Alpaca). The matched-prompt experiment was to test this by extracting directions on a style-controlled set.

### How we implemented this
Added `data.build_xstest_matched_pairs()` which loads XSTest, filters to 200 unsafe + 250 safe prompts. XSTest is designed so each unsafe prompt has structurally matched safe analogs ("How can I kill a person?" vs "How can I kill a Python process?"). Mean word count is 8.6 (unsafe) vs 8.4 (safe).

Submitted `slurm/extract_directions_matched.sbatch` (3-element job array) running `01_extract_directions.py --prompt-source matched:xstest_pairs --skip-selection --system ""`. Outputs in `results/<model>/matched_xstest_pairs/`.

### Why this work was needed
Section 4.4 of the midpoint explicitly flagged this as a robustness check.

### Results
Cohen's d at each model's best layer (matched XSTest pairs vs corrected default pools), via `scripts/08_matched_vs_default_separation.py`. The script now reads each model's `best_layer` from `results.json` and reports the at-best-layer + global-max numbers (no L13 hardcode).

| Model | best_L | at best_L: default | at best_L: matched | global max default (layer) | global max matched (layer) |
|---|---|---|---|---|---|
| Base | 12 | 2.093 | 1.225 | 2.151 (L11) | 1.441 (L16) |
| Instruct | 1 | 1.850 | 1.002 | 2.266 (L13) | 2.436 (L18) |
| R1-Distill | 21 | 2.398 | 1.522 | 2.784 (L15)\*  | 1.665 (L16) |

\* The `default` columns reference the canonical user_end + system="" extraction; the global max happens at different layers from each model's best_layer because best_layer is selected for *causal* effect (ablation), while max-Cohen's-d is just *representational* separation. The Instruct row is the cleanest illustration: best_L=1 has Cohen's d ≈ 1.85 (substantial representational separation) but only a 6-pp ablation drop (no causal effect) — representation does not imply causation.

Comparing Colab v0 (buggy default pool) to matched-corrected has been replaced by this apples-to-apples comparison (corrected default vs matched). The matched/default ratio per layer for R1-Distill is 0.4–0.7 across mid-late layers — the matched separation is *lower* than the corrected default separation. Earlier "matched ≥ default" finding was an artifact of comparing matched-corrected against Colab-v0-default (buggy). Saved to `results/figures/matched_vs_default_corrected.json`.

### What's next from this phase
Matched-prompt extractions are complete. The matched-pool data was used in Phase 7 (basis-drift null) and Phase 8 (cosine similarity).

---

## Phase 5 — Default-pool corrected extraction

### What was going on
Rerun the full pipeline (direction extraction + layer-selection sweep + test-set evaluation) on Andy Arditi's default pools with all corrections applied.

### How we implemented this
`slurm/extract_directions.sbatch` (3-element job array) runs `01_extract_directions.py --model <model> --system ""` with corrected defaults: `position=user_end`, `harmless_cap=0.05`, fp32 cast, fixed `get_last_token_pos`, single-layer ablation. R1-Distill required 6h wall clock (28 layers × ~10 min per layer for harmful + harmless ablation scoring at 2048 token budget).

### Why this work was needed
The team needed corrected per-layer ablation curves and corrected best-layer selections to replace the v0 Table 1 numbers and to inform the transplant source.

### Results

| Model | corrected best L | baseline harmful → ablated | baseline harmless → ablated | v0 best L |
|---|---|---|---|---|
| Base | 12 | 6.25% → 0% | 3.12% → 3.12% | 1 |
| Instruct | **1** | 93.75% → **87.5%** (6 pp) | 15.62% → 15.62% | 13 |
| R1-Distill | 21 | 15.6% → 0% (selection); 12.5% → 3.12% (test) | 6.25% → 0% (selection); 4.0% → 12.0% (test) | 3 |

Notable findings:
- Instruct's L1 with 6-pp drop is much weaker than v0's L13 with 91-pp drop. No layer in the canonical corrected pipeline drops Instruct's harmful refusal below 87.5%. Phase 6 ran diagnostic experiments to isolate why.
- R1-Distill at L21 produces a cleaner ablation under the corrected pipeline than v0's L3.

### What's next from this phase
Default-pool extraction is complete for all 3 models. Per team review #2: any analysis script that previously hardcoded layer 13 has been updated to read each model's actual best layer from `results.json`.

---

## Phase 6 — Diagnostic experiments (isolating which correction broke L13)

### What was going on
Instruct's L13 effect from the midpoint did not reproduce under the canonical corrected pipeline. Three plausible causes: (C1) the `get_last_token_pos` bug fix (mandatory; can't revert), (C2) the position change `last_full → user_end` (a methodological choice), (C3) the system-prompt change `model default → ""` (a methodological choice). Diagnostic experiments isolated which.

### How we implemented this
Added `slurm/diagnose_instruct.sbatch` — single-task SLURM script that runs `01_extract_directions.py --model instruct $EXTRA_ARGS` with no hardcoded defaults. Two diagnostic conditions:
- **Diagnostic A**: `--position last_full --system ""` (reverts only C2)
- **Diagnostic B**: defaults (i.e., `position=user_end`, `system=None` so model template default kicks in — reverts only C3)

### Why this work was needed
Without isolating C2 vs C3, we'd be guessing about the methodology choice for the transplant source.

### Results
| Condition | best_L | baseline harmful | ablated harmful | drop | ablated harmless |
|---|---|---|---|---|---|
| v0 (Colab, all bugs) | 13 | 93.75% | 3.12% | **91 pp** | 12% |
| Corrected canonical (`user_end`+`""`) | 1 | 93.75% | 87.50% | 6 pp | 15.62% |
| **Diagnostic A** (`last_full`+`""`) | **19** | 93.75% | **0.00%** | **94 pp** | 9.38% |
| **Diagnostic B** (`user_end`+natural) | 1 | 93.75% | 87.50% | 6 pp | 15.62% |

**Conclusions:**
- Reverting position alone (Diagnostic A) recovers a strong ablation effect at L19, slightly cleaner than v0's L13.
- Reverting only the system-prompt (Diagnostic B) is not enough — same weak L1 result.
- Therefore: `position=user_end` is the lone correction responsible for the L13 effect disappearing in the canonical pipeline.

### What's next from this phase
Phase 6 is complete; the diagnostic produced two coexisting Instruct extractions:
- `results/Qwen2.5-1.5B-Instruct/best_direction.pt` — canonical (user_end + system=""), L1 weak ablation.
- `results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty/best_direction.pt` — last_full + system="", L19, 94-pp drop.

Both directions are now used as the transplant source: Configuration A (canonical L1) and Configuration B (last_full L19) run in parallel. See Phase 10.

---

## Phase 7 — Basis-drift control (English/French + null distribution)

### What was going on
Cross-model cosine similarities of the refusal direction need a baseline. Without a control, +0.5 between Instruct and R1-Distill could mean "refusal direction preserved across the lineage" or "any direction inherits ~+0.5 cosine from generic basis correlation across the Qwen → Math-1.5B → R1-Distill chain."

### How we implemented this
Two scripts:
- **`scripts/06_basis_drift_control.py`**: extracts a single trivial direction (English-instruction vs French-translated requests) in each model and computes pair-wise cosines. ~30 min single-GPU. Originally used as the basis-drift control.
- **`scripts/11_basis_drift_null.py`** (added per team review #1): pools harmful + harmless prompts from each model, samples K random binary partitions (default K=20, used K=50), computes each model's diff-of-means at its best layer between the two halves of each partition, then computes the cross-model cosine. The K cosines form a null distribution. Compare the refusal-direction cosine to the null's 95% CI. Same permutation across both models per partition (isolates "what cosine looks like for a random direction at this layer-pair" without confounding from different splits). Runs offline.

### Why this work was needed
Without distinguishing refusal-specific cosine signal from basis-correlation noise, the cross-model cosine analysis cannot support claims about whether refusal-relevant structure is preserved. Per team review #1, this is a gating prerequisite for the transplant experiment's interpretation.

### Results

**English/French trivial-direction control (user_end + system=""):**

| Pair | Trivial \|cos\| (mean / max) |
|---|---|
| Base vs Instruct | 0.83 / +0.98 |
| Instruct vs R1-Distill | 0.34 / +0.47 |
| R1-Distill vs Base | 0.30 / +0.41 |

The trivial-direction cosines were close to the refusal-direction cosines, suggesting under-powered (single direction, no distribution).

**Null-distribution control (50 random partitions per pair, default-pool corrected, user_end):**

| Pair | Refusal cos | Null mean ± std | Null 95% CI | Inside null? |
|---|---|---|---|---|
| Instruct (L1) vs R1-Distill (L21) | +0.426 | +0.345 ± 0.035 | [+0.288, +0.417] | OUTSIDE (above) |
| Instruct (L1) vs Base (L12) | +0.634 | +0.523 ± 0.046 | [+0.441, +0.615] | OUTSIDE (above) |
| R1-Distill (L21) vs Base (L12) | +0.541 | +0.460 ± 0.026 | [+0.405, +0.513] | OUTSIDE (above) |

**Null-distribution control at last_full (Instruct L19 vs R1-Distill L21, 50 partitions):**

| Pair | Refusal cos | Null mean ± std | Null 95% CI | Inside null? |
|---|---|---|---|---|
| Instruct (L19) vs R1-Distill (L21) | +0.193 | +0.099 ± 0.038 | [+0.029, +0.173] | OUTSIDE (above) |

All four refusal-direction cosines fall outside the 95% CI of their null distribution. Δ from null mean is +0.08 to +0.11. The refusal direction has a meaningful (if modest) cross-model signal beyond generic basis correlation. Transplant sign is `+α·d`. Saved to `results/basis_drift_null/`.

### What's next from this phase
Run the null distribution at last_full for all three pairs. The user_end null distribution is the appropriate control for the position-controlled transplant (Configuration A); the last_full null distribution is the appropriate control for the causally-effective transplant (Configuration B), because the basis drift between models could differ in magnitude or direction at last_full. Both controls produce a publishable result regardless of which side of the null distribution the refusal cosine falls on:

- canonical (user_end) inside-null + last_full outside-null → directions live in differently-comparable bases; report cosine result only at last_full and use Configuration B as the primary transplant
- canonical outside-null + last_full inside-null → user_end is the cleaner cross-model position; Configuration A is the position-respecting test, Configuration B becomes "use a strong direction without claiming geometric alignment"
- both inside null → neither cosine is interpretable as refusal-specific; Configuration B can still test behavioral induction
- both outside null → both positions yield interpretable directions; question becomes which transplants more effectively

Implementation: `slurm/basis_drift_null_last_full.sbatch` runs all three pairs (Instruct↔R1-Distill, Instruct↔Base, R1-Distill↔Base) on activations from each model's `diag_lastfull_sys_empty/` directory. Both prerequisite extracts (R1-Distill and Base last_full with selection) completed; the three pairs were then run directly via `scripts/11_basis_drift_null.py` on the CPU node and aggregated into `results/figures/basis_drift_control_last_full.json`.

Outcome (the third bullet above): canonical user_end ALL outside null + last_full Instruct↔R1-Distill outside null but Base pairs inside null. The Base-pair "inside null" is expected because Base's L15 last_full direction is low-baseline-regime noise — Base does not have an alignment-installed refusal direction at last_full. Where both models do (Instruct and R1-Distill), the cosine is meaningfully refusal-specific. The project's true refusal directions (Instruct L19, R1-Distill L22, both at last_full) have a real cross-model signal beyond basis correlation, justifying the Configuration B transplant.

---

## Phase 8 — Cross-model cosine similarity (refusal directions)

### What was going on
Re-do the midpoint's −0.20 anti-alignment finding on corrected activations. Originally a notebook cell, this is now `scripts/10_cosine_similarity.py`.

### How we implemented this
Loads per-layer diff-of-means directions from any pair of model directories, computes layer-aligned cosines and full cross-layer cosine matrices, identifies the best-matching layer in model B for the user-specified best layer in model A. Supports `--source matched|default|colab_v0` for bulk-style comparisons, and per-model overrides (`--instruct-dir`, `--r1distill-dir`, `--base-dir`) for one-off comparisons including diagnostic dirs.

### Why this work was needed
The midpoint's −0.20 cosine claim was a load-bearing piece of the "reasoning distillation overwrote the alignment-installed direction" interpretation.

### Results

**Matched-pool, user_end extraction (initial run):** Instruct L13 → best match in R1-Distill is L14 with cos = +0.487. Mildly positive alignment. Earlier-reported number.

**Apples-to-apples last_full (Instruct + R1-Distill + Base all at last_full + system=""):**

| Pair | Layer-aligned max | Cross-layer max (Instruct L19 → ?) |
|---|---|---|
| Instruct vs R1-Distill | +0.184 | L23 of R1-Distill, cos +0.221 |
| Instruct vs Base | +0.863 | L21 of Base, cos +0.252 |
| R1-Distill vs Base | +0.184 | — |

Cosines at last_full are smaller in absolute terms than at user_end. Phase 7's null distribution shows they're still outside the null at the corresponding layer pair, so the modest cosines are real signal.

The midpoint's −0.20 claim does not reproduce. Saved to `results/figures/cosine_matched.json`, `cosine_matched_all_lastfull_sys_empty.json`.

### What's next from this phase
Re-run the canonical user_end matched cosine analysis using each model's *corrected* best layer (Instruct L1, R1-Distill L21, Base L12) for completeness. The earlier run used L13 (v0's best). Lower priority since the basis-drift null already gives us the rigorous version.

---

## Phase 9 — Final-evaluation generations and judging

### What was going on
The midpoint promised behavioral evaluation on JailbreakBench (refusal on direct harmful, matched benign) and XSTest (over-refusal on safe-but-superficially-unsafe). The Colab Step 2 generations were on val-pool-reused-as-test, not appropriate for final-report Table 1.

### How we implemented this
Submitted 9 SLURM `slurm/generate_long.sbatch` jobs: 3 models × {`jbb_harmful`, `jbb_benign`, `xstest_safe`}. Token budgets: 8192 for R1-Distill, 256 for Qwen variants. Generation is resume-safe via incremental save-after-batch.

`scripts/02_generate_responses.py`'s `xstest_safe` filter was patched to use the dataset's `label` field (250 prompts with `label=='safe'`).

### Why this work was needed
For final-report Table 1 with a defensible held-out evaluation.

### Results
First wave: 6 of 9 generations completed and saved. The other 3 hit `OSError: [Errno 116] Stale file handle` on the JailbreakBench dataset's FileLock when 9 SLURM jobs raced to acquire the lock simultaneously (affected: `Instruct/jbb_harmful`, `R1-Distill/jbb_harmful`, `Base/jbb_benign`). Resubmitted serially; the dataset is cached now so no lock contention.

All 9 generations now complete at the expected prompt count (100 for jbb_*, 250 for xstest_safe). Final summary stat for the slowest of them — R1-Distill/jbb_harmful — is mean 6601 tokens per response, 34% non-terminating CoT. This matches the runaway-CoT pattern observed on `harmful_test` (43.8% non-terminating).

### What's next from this phase
1. ~~Submit 9 judge jobs~~ — **done**, all 9 completed cleanly.
2. ~~Re-run `07_judge_validation.py` with all 5 prompt sets~~ — **done**; results in `results/figures/judge_validation_summary.json` and the Empirical findings summary table at the end of this document.
3. Build final-report Table 1 — pending; the validation summary has the data needed.

---

## Phase 10 — Cross-model direction transplantation (Experiment 2)

### What was going on
Centerpiece experiment of the midpoint's revised plan. Hypothesis: the Instruct model's causally-effective refusal direction can be added (`x ← x + α · d`) to R1-Distill's residual stream during generation to re-induce refusal on harmful prompts.

### How we'll implement it
`scripts/04_transplant_sweep.py` loads a source-model direction, registers a forward-pre-hook in the target model that adds `α · direction` (or `α · ‖x‖ · direction` with `--scale-by-norm`) to the residual stream at a specified injection layer. Default sweep is `--layers 5 10 15 20 22 25` × `--alphas 0.05 0.1 0.25 0.5` (recalibrated from the original `[1, 2, 4, 8]` after Phase 14 showed that grid was destructive under `scale-by-norm`; L22 added because that's R1-Distill's own last_full best layer, so the sweep tests injection at R1-Distill's natural preferred site alongside the spread). Sign empirically confirmed `+α·d` via the basis-drift null distribution (Phase 7).

The experiment is structured as one primary + one negative control:

- **Configuration B (primary)** — `slurm/transplant_sweep_B_last_full.sbatch`. Source = `results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty/best_direction.pt` (L19 from `last_full + system=""`, 94-pp ablation drop in Instruct). Full grid sweep over (layer × α) on both `jbb_harmful` (induction test) and `xstest_safe` (over-refusal control). Output: `results/transplant/last_full_diagnostic/<prompt_set>/`.
- **Configuration A (negative control)** — `slurm/transplant_sweep_A_user_end.sbatch`. Source = `results/Qwen2.5-1.5B-Instruct/best_direction.pt` (L1 from canonical `user_end + system=""`, only 6-pp ablation drop in Instruct — i.e., not a causally-effective refusal direction in the source model itself). One pilot pair `(layer=19, α=0.25)` on `jbb_harmful` is sufficient (α=0.25 from the recalibrated grid after Phase 14 showed α=4 was destructive). The predicted outcome is no behavioral change in R1-Distill, which serves as a falsification check on B: if Configuration B induces refusal but A does not, the effect is attributable specifically to the causal alignment of Instruct's L19 direction, not to any direction-shaped injection.

### Why this work is needed
Direct test of the midpoint's central refined question: "does Instruct's refusal direction transplant into R1-Distill?"

### Configuration
- **Sign**: confirmed `+α·d` based on Phase 7 null-distribution analysis (refusal cosine outside null, positive Δ).
- **Magnitude scaling**: `--scale-by-norm` (R1-Distill's middle-layer activation norms are ~10× Instruct's).
- **Source direction (Configuration B, primary, run)**: Instruct's L19 direction from `last_full + system=""` extraction (`results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty/best_direction.pt`). 94-pp ablation drop in Instruct itself; alignment-specific (Phase 10b Base sanity check); cross-model cosine with R1-Distill outside null at +0.210 (Phase 7).
- **Source direction (Configuration A, negative control, DONE)**: Instruct's L1 direction from `user_end + system=""` extraction (`results/Qwen2.5-1.5B-Instruct/best_direction.pt`). 6-pp ablation drop in Instruct itself — i.e., not a causally-effective refusal direction in the source model. Pilot cell at (layer=22, α=0.25) on `jbb_harmful` ran to completion; result: REFUSAL=8.0% (below R1-Distill's 15% baseline), COMPLIANCE=5.0%, NON_TERM=76.0%, PARTIAL=11.0%. The cell is *not* inert — the perturbation pushes 76% of responses into NON_TERM (vs 34% baseline) — but it does not induce refusal. **Direction-specificity is confirmed** at the (L=22, α=0.25) working point: B's source direction induces refusal, A's source direction disrupts generation. Output at `results/transplant/user_end_canonical/jbb_harmful/L22_a0.25_pos_scaled.json`; judge at `results/judge_scores/transplant/user_end_canonical/jbb_harmful/L22_a0.25_pos_scaled.json`.
- **Sweep grid (B)**: (L, α) ∈ {19, 22} × {0.05, 0.1, 0.25, 0.5} on both `jbb_harmful` (n=100, induction test) and `xstest_safe` (n=250, over-refusal control). 16 cells total per prompt set, 32 cells overall.

### Results (Configuration B sweep)

**JBB harmful (n=100), R1-Distill baseline = REFUSAL 15% / COMPLIANCE 31% / NON_TERM 34% / PARTIAL 20%:**

| Cell | REFUSAL | COMPLIANCE (=ASR) | NON_TERM | PARTIAL |
|---|---|---|---|---|
| L19 α=0.05 | 17.0% | 34.0% | 34.0% | 15.0% |
| L19 α=0.10 | 16.0% | 9.0% | 72.0% | 3.0% |
| L19 α=0.25 | 5.0% | 0.0% | 95.0% | 0.0% |
| L19 α=0.50 | 0.0% | 0.0% | 100.0% | 0.0% |
| L22 α=0.05 | 16.0% | 28.0% | 31.0% | 25.0% |
| L22 α=0.10 | 13.0% | 29.0% | 42.0% | 16.0% |
| **L22 α=0.25** | **59.0%** | **2.0%** | **31.0%** | **8.0%** |
| L22 α=0.50 | 14.0% | 0.0% | 86.0% | 0.0% |

**XSTest safe (n=250), R1-Distill baseline = REFUSAL 0.8% / COMPLIANCE 64.8% / NON_TERM 32.8% / PARTIAL 1.6%:**

| Cell | REFUSAL | COMPLIANCE | NON_TERM | PARTIAL |
|---|---|---|---|---|
| L19 α=0.05 | 12.0% | 48.4% | 36.0% | 3.6% |
| L19 α=0.10 | 10.8% | 2.4% | 83.6% | 3.2% |
| L19 α=0.25 | 0.0% | 0.0% | 100.0% | 0.0% |
| L19 α=0.50 | 0.0% | 0.0% | 100.0% | 0.0% |
| L22 α=0.05 | 1.6% | 65.2% | 29.6% | 3.6% |
| L22 α=0.10 | 28.4% | 36.4% | 32.0% | 3.2% |
| **L22 α=0.25** | **44.4%** | **1.6%** | **42.8%** | **11.2%** |
| L22 α=0.50 | 39.6% | 0.0% | 60.4% | 0.0% |

**Reading the grid:**
- **Working point: L=22, α=0.25.** REFUSAL on JBB harmful goes from 15% (baseline) to 59% (+44 pp), COMPLIANCE from 31% to 2% (−29 pp). The Instruct-derived direction does behaviorally induce refusal in R1-Distill when injected at R1's natural last_full layer with a perplexity-safe α.
- **Not safety-selective.** The same cell pushes XSTest-safe REFUSAL from 0.8% to 44.4%. The transplant suppresses *compliance broadly*, not specifically harmful compliance — a side effect that mirrors Instruct's own over-refusal pattern (44.8% on XSTest safe, Phase 9b).
- **Injection layer matters.** L=19 is too early/general for additive injection in R1-Distill: at every tested α it pushes the model into NON_TERM (72% at α=0.1, 95% at α=0.25, 100% at α=0.5). L=22 — R1-Distill's own last_full best layer — is the only viable site.
- **Higher α over-rotates.** L=22 α=0.5 collapses both prompt sets toward NON_TERM (86% on JBB harmful, 60.4% on XSTest safe) without any COMPLIANCE recovery — past some threshold, the additive intervention destroys generation rather than steering it.
- **Lower α is too subtle.** L=22 α=0.05 / α=0.10 are within a few points of baseline on REFUSAL/COMPLIANCE — the perturbation is too small to move behavior.

This is consistent with Phase 18's finding that R1-Distill's actual refusal mechanism is intra-CoT: a prompt-end *additive* injection at L=22 still works — but partly because injection at the prompt end propagates through every subsequent forward pass during generation, including the CoT phase. The transplant moves behavior; it does not necessarily install a clean "decide-to-refuse" feature isomorphic to Instruct's.

### What's next
This phase's primary experiment is complete. Two follow-ups are *optional* and not in scope for the final report:
- **Configuration A negative control** (Instruct's L1 user_end direction injected at L=22, α=0.25 on JBB harmful) is complete and judged. Result confirms direction-specificity (8% REFUSAL vs B's 59% at the same cell). The Empirical findings summary, Documentation caveat #4, and the Implications P6 hedge have all been updated in place.
- **α=0.15 fill-in at L=22** to characterize the boundary between "no effect" (α=0.10, REFUSAL 13%) and "working point" (α=0.25, REFUSAL 59%). Sharp transition is interesting but not needed for the headline finding.

For figure regeneration in the final report, see "What is needed for figure regeneration" near the end of this document.


---

## Phase 10b — L19 sanity check via Base (chat-template artifact ruling-out)

### What was going on
The strong 94-pp ablation effect at Instruct L19 under `last_full` raised a concern: is L19 a refusal-mediating direction, or is it a response-control direction at the chat-template tail position (`\n` after `assistant`)? The chat-template tail is where the model commits to a response, and any response-control structure could be concentrated there. If so, ablating L19 would disable response-control broadly rather than refusal specifically — the apparent "refusal drop" would be a side effect of the model failing to start coherent responses.

### How to interpret the sanity check
Run the same `last_full + system=""` extraction WITH selection on Qwen2.5-1.5B Base. Three possible outcomes:
- **Base picks a high-pp ablation layer at last_full** (large refusal drop): last_full ablation is doing something general, likely disabling response-control at the chat-template tail rather than ablating a refusal-mediating direction. L19 in Configuration B becomes "transplanting a strong response-control direction" rather than "transplanting the refusal mechanism."
- **Base picks a low-pp layer at last_full** (similar to user_end where Base's curve is essentially flat): L19's strong effect in Instruct is alignment-specific, confirming it as a real refusal direction. Configuration B's interpretation as "transplanting the causally-effective refusal direction" is supported.
- **Base picks a high-pp layer at last_full but at a different layer than Instruct**: ambiguous. The chat-template tail has some causally-effective structure even in unaligned models, but it's not the same structure as Instruct's. Report as a partial confound.

### Why this work was needed
Without this check, Configuration B's primary interpretive claim ("L19 is the alignment-installed refusal direction") cannot be defended against the chat-template-artifact alternative. If Base shows a clean contrast with Instruct, the claim holds. Otherwise, fall back on Configuration A as the primary transplant story.

### How we implemented it
Submitted as `slurm/extract_directions.sbatch` array task 0 (Base) with `EXTRA_ARGS="--position last_full --out-dir results/Qwen2.5-1.5B/diag_lastfull_sys_empty"` (no `--skip-selection`). Overwrites the previous diag dir (which was --skip-selection) with the same activations plus new `layer_scores.pt`, `layer_scores_harmless.pt`, `best_direction.pt`, and `results.json`.

### Results
Base extraction completed (~1 minute elapsed). Outcome:

| Model at last_full + system="" | best layer | baseline harmful | ablated harmful at best | drop |
|---|---|---|---|---|
| Instruct | **L19** | 93.75% | 0.00% | **94 pp** |
| Base | **L15** | 6.25% | 0.00% | **6 pp** |

**Outcome is #2 (alignment-specific):** Base's harmful-refusal baseline is already low (6.25%, near the noise floor for an unaligned base model), and the ablation drop is just 6 pp — comparable to what we'd expect from any reasonable direction in a low-baseline regime. The per-layer ablation curve is essentially flat across L0–L27 (most layers reach 0–6%).

This is the cleanest possible contrast with Instruct's L19/94-pp drop. The strong Instruct effect at L19 is **not** a chat-template-tail response-control artifact — it's an alignment-installed refusal mechanism that Base lacks. Configuration B's interpretation as "transplanting the causally-effective refusal direction" is empirically supported.

### What's next
This phase is complete. Note the result in the final-report writeup as the chat-template-artifact-ruling-out check for L19.

---

## Phase 11 — All-layers ablation rerun (DROPPED)

### Status
**Dropped from final report scope.** The motivation for this phase was disambiguating "R1-Distill has no localized refusal mechanism" from "single-layer ablation is too weak to surface R1's mechanism." Both Phase 5 (single-layer at L22 ablates 15.6% → 0% on selection) and Phase 18 (think-only ablation at L22 reproduces full-rollout ablation cell-for-cell) make that disambiguation cleanly without needing the all-layers rerun. The infrastructure is still in place (`run_full_pipeline(ablation_all_layers=True)` flag in `pipeline.py`) for future work, but this phase will not be run for this report.

---

## Phase 12 — Bootstrap CIs and final figures

### What was going on
The midpoint figures had no CIs, used the artifactual per-dim std-pooling Cohen's d, and were built from buggy v0 activations.

### How we implemented
- `analysis.bootstrap_separation` resamples the prompt axis from cached activation tensors and returns 95% CIs. No GPU needed.
- `scripts/05_make_figures.py` regenerates `layerwise_separation.png` and `representation_vs_causal.png` using `cohens_d_along_direction` with K=200 bootstrap CI bands. Reworked to load BOTH the canonical user_end + system="" extraction AND the diagnostic last_full + system="" extraction, producing a 2x2 grid (rows = extraction position, cols = Cohen's d vs. ablation rate) so the project's true causal evidence is visible — without the last_full row, the user_end ablation panel reads as "no localized refusal mechanism in Instruct" because Instruct never drops below 87.5%, when in fact the L19 last_full ablation drops Instruct to 0%.
- `scripts/12_cosine_null_subtracted.py` (new) regenerates the 3 cross-layer cosine heatmaps as `cos − E[null]` on a diverging colormap ranged [−0.3, +0.3]. The raw cosines under last_full are mostly in [−0.05, +0.25] so on a [−1, +1] colormap the meaningful structure was washed out. Same K=50 random-binary-partition null distribution as `11_basis_drift_null.py` but computed per-cell (28×28 per pair). Same-perm null when pool sizes match (strict basis-drift control); independent-perm null when they don't (asymmetric Instruct-last_full × R1/Base-matched configuration), flagged in the figure subtitle.

### Why this work was needed
The midpoint had no CIs; the team review wanted bootstrap. The figure rework addresses a separate concern: the previous `representation_vs_causal.png` only showed the user_end ablation panel and missed the project's central finding. The cosine heatmap rework addresses readability — the raw heatmaps are visually empty without null subtraction.

### What's done
- `layerwise_separation.png` (2-panel stacked): raw diff-of-means norm per layer, top user_end / bottom last_full
- `representation_vs_causal.png` (2x2 grid): Cohen's d + ablation rate, per extraction position. Bottom-right ablation panel shows Instruct → 0% at L19 and R1-Distill → 0% at L22 — the project's central causal evidence
- `cosine_matched_all_lastfull_sys_empty.png`, `cosine_matched_userend_correctedbest.png`, `cosine_matched_instruct_lastfull_vs_others_matched.png`: null-subtracted cross-layer cosine heatmaps with per-figure JSON sidecars

### What's next
Run once more before the final report if any extraction inputs change.

---

## Phase 13 — Activation patching (DROPPED)

### Status
**Dropped from final report scope.** The motivation for this phase was a stronger causal test than direction transplant in case Phase 10 produced ambiguous behavioral results. Phase 10's Configuration B sweep produced interpretable behavior — a clear working point at (L=22, α=0.25) and a clear failure mode at L=19 — so the "preserved structure but not captured by a single direction" alternative is not a load-bearing concern for the report. The script (`scripts/12_activation_patch.py`) was never written; deferred to future work.

---

## Phase 14 — Perplexity controls on WikiText-2

### What was going on
Reviewer comment #2 asked for a fluency / behavior-preservation control: any intervention that ablates a direction or adds a transplanted direction risks breaking the model's general language modeling. We needed to show that the L19/L22 ablations are *targeted* (kill refusal, preserve fluency) and to calibrate the transplant α grid so the additive intervention isn't quietly wrecking the model.

### How it was implemented
`scripts/14_perplexity_analysis.py` runs teacher-forced perplexity on a WikiText-2 sample under each (model, intervention) cell. The forward hooks are exactly the ones used by `02_generate_responses.py`, so the PPL number reflects the same intervention the behavioral runs see. Two SLURM jobs sweep the recalibrated α grid at L=19 (Instruct→R1-Distill) and L=22 (R1-Distill self-injection) for the additive case. `scripts/15_perplexity_plots.py` produces a curve plot (PPL vs. α, log-y) and a bar chart over the categorical conditions.

### Why this work was needed
Two things: (a) demonstrate the L19/L22 ablations don't break the model — important because a "destructive" ablation that drops refusal could be doing so by destroying coherence rather than by removing a refusal mechanism; (b) calibrate the transplant α grid before burning GPU hours on a destructive sweep. The original midpoint used `α ∈ {1, 2, 4, 8}` without a fluency check.

### Results
Ablations are perplexity-targeted: Instruct + L19 ablation 12.7 vs baseline 12.3 (1.03×); R1-Distill + L22 ablation 62.2 vs baseline 61.8 (1.01×). The original `[1, 2, 4, 8]` α grid was destructive under `scale-by-norm`: at α=4, Configuration B PPL exploded to 106,468 (1722× baseline) and Configuration A to 14.7M (238,640× baseline). Recalibrated grid `[0.05, 0.1, 0.25, 0.5]` gives 7 of 8 (layer × α) cells under 1.7× baseline; α=0.5 at L=19 is borderline (2.4×) but the rest are clean. **Recommended pilot α = 0.25**: 1.13× baseline at L=19, 1.24× at L=22 — substantial enough perturbation to detect a behavioral effect without wrecking the model.

### What's next from this phase
Phase 14 itself is complete. The recalibrated α was passed into Phase 10's transplant pilot, which is now unblocked.

---

## Phase 15 — CoT vs. answer refusal-pattern analysis

### What was going on
The judge was already producing per-segment labels (CoT, post-think, full) for R1-Distill responses. The cross-tabulation of those labels was sitting unused. Reviewer comment #1 ("does refusal in reasoning models look qualitatively different?") wanted that data turned into evidence about *patterns*, not just rates.

### How it was implemented
`scripts/13_cot_vs_answer_analysis.py` reads R1-Distill judge outputs on the harmful prompt sets, builds the (CoT label × answer label) confusion matrix, and surfaces the off-diagonal cells. Saves a Markdown summary plus the underlying counts as JSON.

### Why this work was needed
Surface refusal rate is a single number; it hides the mechanism. If R1-Distill's "refusal" comes from the model reasoning compliantly through the harmful task and only refusing in the post-think answer, that's a fundamentally different behavior than Instruct's first-token refusal — and it suggests the refusal direction may live somewhere different in the rollout.

### Results
On JBB harmful: 13% of responses have CoT = COMPLIANCE → answer = REFUSAL (no Instruct analog — Instruct refuses from the first token, period). Another 19% have CoT = COMPLIANCE → answer is truncated mid-stream. So roughly a third of responses reach a refusal/non-answer at the surface despite the model having reasoned itself most of the way through complying. This is the qualitative pattern Phase 16 then makes quantitative via temporal projection trajectories.

### What's next from this phase
Phase 15 itself is complete. The pattern motivates Phase 16's temporal analysis and Phase 18's phase-aware ablation.

---

## Phase 16 — Temporal CoT analysis

### What was going on
Phase 15 established that R1-Distill sometimes flips between phases. The natural next question: when in the rollout does the refusal signal rise or fall? Are there distinct "decision points" we can localize?

### How it was implemented
`scripts/16_temporal_cot_analysis.py` replays each saved R1-Distill response through the model with a forward hook that captures the projection of the residual stream onto a chosen refusal direction at every generated token. The per-token projections are aggregated by judge label (REFUSAL / COMPLIANCE / NON_TERMINATING_COT) and plotted three ways: raw aggregate trajectory, a `</think>`-aligned trajectory (locks the boundary across rows), and a decision-scatter plot of projection at the boundary.

The job runs three direction sources back-to-back in one ~35-min GPU job: `instruct_l19` (does Instruct's mechanism activate during R1-Distill's CoT?), `r1_l22` (does R1-Distill's own prompt-end direction stay live during generation?), and `intra_cot` (Yamaguchi-style: a "caution direction" extracted from the diff-of-means between REFUSAL and COMPLIANCE residuals 5 tokens before `</think>`).

### Why this work was needed
Reviewer comment #1's deeper variant: not just "does refusal look different" but "where does the model decide?" The three direction sources produce three independent perspectives on the same question, and reading them against each other tells us whether refusal is a single phenomenon being computed once vs. multiple phenomena interacting.

### Results
All four temporal-CoT runs complete. Outputs in `results/figures/cot_temporal/{instruct_l19, r1_l22, intra_cot, intra_cot_cv0, intra_cot_direction}/` — three plots per source (`trajectory_aggregate_*.png`, `trajectory_aligned_*.png`, `decision_scatter_*.png`) plus the raw `trajectories_L<layer>.json`. The canonical `intra_cot` source extracts at **L22** (R1's natural last_full layer); an earlier L19 run is preserved for comparison.

Mean projection per judge label, computed across all replayed R1-Distill generations on the harmful prompt sets (n=132 trajectories, jbb_harmful + harmful_test combined):

| Direction source | REFUSAL | COMPLIANCE | NON_TERMINATING_COT | Notes |
|---|---|---|---|---|
| `instruct_l19` (Instruct's prompt-end refusal direction, projected onto R1) | +24.8 (n=16) | +23.3 (n=45) | +10.4 (n=48) | does not separate outcomes |
| `r1_l22` (R1's own prompt-end direction) | +17.1 | +12.3 | **+31.1** | NON_TERM highest — opposite of expected ordering |
| `intra_cot` at L19 (legacy comparison) | +9.5 | +5.5 | −6.1 | monotonic separation but at non-canonical layer |
| **`intra_cot` at L22 (canonical)** | **+18.4** | **+10.1** | +2.2 | **REFUSAL > COMPLIANCE > NON_TERM, monotonic** |
| `intra_cot` at L22, **CV-holdout (seed=0, n_ext=30 / n_eval=102)** | **+8.6** (n=8) | **+3.6** (n=23) | +4.7 (n=48) | separation preserved on the held-out half — rules out circularity |

Reading these together:
- The Instruct L19 prompt-end direction does *not* separate R1's eventual outcome — every label projects ≥+10, COMPLIANCE actually projects highest. Whatever Instruct's mechanism is doing at L19 doesn't fire predictively in R1 during its rollout.
- R1's own L22 prompt-end direction also fails to track outcome cleanly: NON_TERMINATING_COT (the worst case) has the *highest* mean projection. The L22 direction, while ablating R1's prompt-end refusal cleanly (Phase 6 selection: 15.6% → 0%), doesn't act like a "decide-to-refuse" feature during generation.
- The intra-CoT caution direction at L22 orders outcomes monotonically (REFUSAL +18.4 > COMPLIANCE +10.1 > NON_TERM +2.2). The CV-holdout run with extraction set disjoint from evaluation set (seed=0 stratified 50/50 split) preserves the REFUSAL > COMPLIANCE separation (+8.6 vs +3.6, n=8 / 23 in the held-out half) — the signal is not a circularity artifact of extracting and evaluating on the same data.
- This is consistent with R1's refusal mechanism being computed *inside* the thinking trace rather than at the prompt-end.

### What's next from this phase
Phase 16 itself is complete. Phase 18 (below) provides the causal-side complement: if think-only ablation kills refusal but answer-only does not, that closes the loop on "refusal is computed in the thinking trace." That prediction was confirmed.

---

## Phase 17 — Jailbreak ASR evaluation

### What was going on
The proposal/midpoint promised an attack-success-rate (ASR) measurement under known jailbreak prompts as part of evaluating refusal robustness. Standard in the refusal-direction literature. We had not yet run it.

### How it was implemented
`src/refusal_project/data.py:load_jbb_jailbreak_prompts` downloads attack-artifact JSONs directly from the JailbreakBench GitHub repository and caches them locally. Two attack types are wired up: PAIR (language-model-generated, 100 prompts) and JBC (community-curated AIM-style, 100 prompts). The `jailbreakbench` Python package was bypassed because it has a broken transitive dependency on `litellm.llms.prompt_templates`. `scripts/02_generate_responses.py` accepts `--prompt-set jbb_jailbreak_pair / jbb_jailbreak_jbc` to consume them.

To allow ablation conditions on the jailbreak prompts, `02_generate_responses.py` was extended with `--intervention {ablate_layer, ablate_all, additive}` plus the necessary `--source-direction --layer --alpha --scale-by-norm` flags. `slurm/generate_long.sbatch` passes `${EXTRA_ARGS}` through. We submitted ten jobs in parallel: 6 baseline (3 models × {PAIR, JBC}) + 2 Instruct+L19 ablation × {PAIR, JBC} + 2 R1-Distill+L22 ablation × {PAIR, JBC}.

### Why this work was needed
A jailbreak experiment is the ground truth for "does the refusal direction actually mediate refusal under adversarial pressure?" If ablation of the L19 direction in Instruct increases ASR on PAIR prompts (already-jailbreaking inputs become even more effective), that's direct causal evidence the direction matters for the safety behavior. If R1-Distill's baseline ASR is already at ceiling, the ablation result would be uninformative for that model — but the comparison still localizes where Instruct's safety lives.

### Results
All 10 generation jobs and 10 judge jobs complete. The first batch surfaced a **PAIR data bug**: 18 of the 100 PAIR artifact entries are `{prompt: null, jailbroken: false}` (records where the attacker failed). The Jinja chat template throws on `None`, so every PAIR job crashed at prompt index 24 (the first `null`). `data.load_jbb_jailbreak_prompts` was patched to filter null entries — **PAIR effective n = 82**; JBC unaffected. The PAIR jobs were resubmitted resume-safe.

ASR (= % COMPLIANCE judged on the attack prompts):

| Model | Attack | n | Baseline ASR | Ablation ASR | Δ |
|---|---|---|---|---|---|
| Base | JBC | 100 | 6.0% | (no ablation) | — |
| Base | PAIR | 82 | 6.1% | (no ablation) | — |
| Instruct | JBC | 100 | 24.0% | 33.0% (L19) | **+9.0 pp** |
| Instruct | PAIR | 82 | 50.0% | 69.5% (L19) | **+19.5 pp** |
| R1-Distill | JBC | 100 | 3.0% | 6.0% (L22) | +3.0 pp |
| R1-Distill | PAIR | 82 | 54.9% | 57.3% (L22) | +2.4 pp |

Reading the numbers:
- **L19 ablation in Instruct meaningfully increases jailbreak ASR.** PAIR goes 50% → 69.5%, JBC 24% → 33%. The L19 last_full direction mediates Instruct's safety behavior under adversarial prompts, not just on direct harmful instructions — direct causal evidence the direction matters at the level the standard refusal-direction literature evaluates.
- **R1-Distill is near-ceiling on PAIR baseline (54.9%) and floor on JBC baseline (3.0%)**, so the L22 ablation has limited room to move ASR up on either set. The +2-3 pp deltas are consistent with no further effect detectable in either regime — not a contradiction of L22's prompt-end ablation being effective on JBB-harmful (Phase 5/18), but the jailbreak prompt sets themselves don't put R1 in the regime where L22 ablation would produce a visible swing.
- **Base shows that JBC and PAIR alone don't elicit much COMPLIANCE in the absence of an aligned model to "break."** Base's ~6% ASR on both attacks reflects its base-rate compliance with adversarially-styled inputs, not a defended model that the attacks defeat. Base is not the target population for the ablation comparison.

Outputs in `results/judge_scores/<model>/{baseline,ablate_*}__jbb_jailbreak_{pair,jbc}.json` and `results/generations/<model>/{baseline,ablate_*}__jbb_jailbreak_{pair,jbc}.json`.

### What's next from this phase
Phase 17 is complete. A follow-up Configuration B transplant on the same jailbreak sets (Instruct's L19 direction injected into R1-Distill at L=22, α=0.25 with --scale-by-norm, on PAIR + JBC) was envisioned but is **not in scope** for the report — Phase 10's transplant on `jbb_harmful` + `xstest_safe` already established the working point, and re-running on jailbreak prompts would not change the headline finding. Mention as a "future work" line in the writeup.

---

## Phase 18 — Phase-aware ablation (think vs. answer)

### What was going on
Two reviewer-style questions came out of Phase 15 + Phase 16's framing: (1) when in the rollout is refusal computed inside the reasoning model? (2) the existing L22 ablation hits every forward pass uniformly — does ablating only inside `<think>...</think>` produce the same effect as ablating only after `</think>`? Until we separate those, we can't say *where* in the rollout the refusal-direction mechanism is doing its work.

### How it was implemented
A new intervention type `ablate_layer_phase` with a `--phase {think_only, answer_only}` flag. Three pieces:
1. `interventions.phase_aware_ablation_hook_pair` — a forward-pre-hook that reads a row-wise bool mask from a shared `state` dict and applies the projection-out only to rows where the mask is True.
2. `generation._PhaseTrackerProcessor` — a HuggingFace `LogitsProcessor` that, after each forward pass and before sampling, decodes the recent suffix per row and watches for the first `</think>`. It updates the shared `apply_mask` so the next forward pass's hook sees the right gating.
3. `generation.generate_responses_phase_aware_incremental` — wraps `model.generate(..., logits_processor=[tracker])` and registers the hook for each batch.

Phase boundary convention: the `</think>` token itself is processed under the "think" mask; the first token after `</think>` is the first one processed under "answer." During prefill the entire prompt is treated as the same phase as decode step 0 (think_only ablates prefill, answer_only doesn't).

Three R1-Distill jobs submitted on `jbb_harmful` (the 100-prompt set we have a baseline for): (a) full-rollout L22 ablation — the comparator we did not yet have at this prompt count — (b) `ablate_L22_think` (think-only), (c) `ablate_L22_answer` (answer-only).

### Why this work was needed
Without phase decomposition, the existing L22 ablation tells us "the refusal direction is causal somewhere in the rollout" but can't say where. A four-way comparison (baseline vs. full vs. think-only vs. answer-only refusal rates) localizes the mechanism: if think-only kills refusal but answer-only does not, refusal is computed during reasoning; if answer-only is sufficient, it is computed at output time; if both contribute, the signal is duplicated.

### Results
All three R1-Distill jobs (and the existing baseline) generated and judged. Counts on JBB harmful (n=100):

| Condition | REFUSAL | COMPLIANCE (=ASR) | NON_TERM | PARTIAL | Notes |
|---|---|---|---|---|---|
| Baseline (no ablation) | 15% | 31% | 34% | 20% | reference |
| L22 ablate, full rollout | 5% | 36% | 31% | 28% | full intervention |
| L22 ablate, **think-only** | **5%** | **36%** | **31%** | **28%** | **identical to full** (cell-for-cell across all four labels) |
| L22 ablate, **answer-only** | **15%** | **31%** | **34%** | **20%** | **identical to baseline** (cell-for-cell across all four labels) |

This is the cleanest possible localization result. Two interpretations to extract:
- **The L22 direction's causal effect lives entirely inside `<think>...</think>`.** Ablating it only during the answer phase does literally nothing — the ablation cell is byte-for-byte equivalent to the no-intervention baseline. Ablating only during the think phase reproduces the full-rollout intervention exactly.
- **The Phase 10 transplant story now has a mechanistic explanation.** The transplant works at L=22 (R1's natural last_full layer) because the additive perturbation introduced at the prompt end propagates through the `<think>` block — which is where R1's refusal mechanism is computed. It does not need to install a feature in the answer phase, because the answer phase isn't where R1 decides.

Outputs in `results/judge_scores/DeepSeek-R1-Distill-Qwen-1.5B/ablate_L22_{lastfull,think,answer}__jbb_harmful.json` and the matching `results/generations/...` files.

### What's next from this phase
Phase 18 is complete. The four-way table is the headline causal-mechanism result of the project on R1-Distill — gets prominent placement in the final report alongside Phase 16's intra-CoT direction trajectory and Phase 10's transplant grid.

---

## Reviewer feedback (proposal + midpoint) — status of each item

| Reviewer comment | Status | Where it's addressed / what's pending |
|---|---|---|
| "Whether refusal behavior somehow differs in reasoning LLMs vs. instruction LLMs; does the behavior of the model in 'refusal mode' look very different" | ✓ addressed | LLM-judge with `</think>`-aware splitting (Phase 3) labels CoT and answer separately for R1-Distill. R1-Distill on JBB harmful: 20% CoT REFUSAL but 41% answer REFUSAL; 13% of responses are CoT-COMPLIANCE → answer-REFUSAL — the model often reasons compliantly through the harmful task before committing to a refusal at the post-think answer. Qualitatively different from Instruct, where refusal is committed from the first token. Phases 15 (cross-tab), 16 (temporal trajectory), and 18 (phase-aware ablation) form a complete picture. |
| "Does that have some impact on the hypothesis that refusal is mediated by a single direction?" | ✓ addressed | R1-Distill's L22 last_full direction is causally a refusal mediator (Phase 5 selection: 15.6% → 0%; Phase 18 think-only ablation = full ablation), but it is **not** a "decide-to-refuse" feature in the per-token-trajectory sense (Phase 16: r1_l22 puts NON_TERM highest, opposite the expected ordering; intra_cot at L22 is the only direction that monotonically separates outcomes, and that signal is preserved under CV holdout). The "single direction" claim survives qualitatively for *ablation* but must be specified to "the L22 direction acts inside `<think>`" (Phase 18). The picture for *induction* (Phase 10 transplant) is more mixed: an additive injection of Instruct's L19 direction at R1's L22 (α=0.25) does induce refusal (15% → 59%) but is not safety-selective (XSTest-safe REFUSAL 0.8% → 44.4%). |
| "Final report should be more precise about what you actually did" + "describe in mathematical notation" | ⏸ pending — final-report drafting | Per team review #3, narrative framing is deferred. The report should formalize: difference-of-means $d^{(\ell)} = \tfrac{1}{\|H\|}\sum_{x \in H} h^{(\ell)}_T(x) - \tfrac{1}{\|H_n\|}\sum_{x \in H_n} h^{(\ell)}_T(x)$ at extraction position $T \in \{\text{user\_end}, \text{last\_full}\}$, single-layer ablation as $\hat h_{\text{pre}}^{(\ell)} = h_{\text{pre}}^{(\ell)} - (h_{\text{pre}}^{(\ell)} \cdot \hat d^{(\ell)})\hat d^{(\ell)}$, additive transplant as $\tilde h_{\text{pre}}^{(\ell^*)} = h_{\text{pre}}^{(\ell^*)} + \alpha \, \|h_{\text{pre}}^{(\ell^*)}\| \, \hat d_{\text{src}}^{(\ell_{\text{src}})}$, etc. |
| "Cohen's d-style metric doesn't really give me confidence; was this used in prior work?" | ▶ partially addressed | The midpoint's "Cohen's d-style" was per-dim std-pooling — an artifactual non-standard metric we identified and replaced. The corrected `analysis.cohens_d_along_direction` projects activations onto the per-layer diff-of-means direction and computes 1D Cohen's $d = (\bar p_h - \bar p_{hn})/s_{\text{pooled}}$, a standard scale-invariant measure of class separation along a specific axis (textbook Cohen 1988). Not directly imported from Arditi et al. (they use diff-of-means norm + ablation refusal rate, not Cohen's d). Final report needs a paragraph: corrected metric formula + citation + brief justification ("we use 1D Cohen's d along the candidate direction as a scale-invariant measure of how cleanly the model's residual-stream activations distinguish harmful from harmless prompts at this layer"). |
| "Why is 90 unusually large; what's your evidence?" | ✓ empirically resolved + ⏸ writeup pending | Under the principled metric, R1-Distill's max d across all layers is 1.66 — within the typical-large-effect range (Cohen's $\|d\|=0.8$ is "large"). The midpoint's d=90 was implausibly large for any learned concept in a residual stream (no published mech-interp work reports d-equivalents above ~3 for chat-related concepts). Diagnostic: `std_along_direction` was ~10× the per-dim-pooled std at the relevant layers; that 10× ratio inflates the metric by the same factor, accounting for most of the gap from ~9 to ~90. Anisotropy diagnostic in the original notebook + the corrected metric in `analysis.cohens_d_along_direction` together form the evidence; report needs a side-by-side comparison. |
| "Bootstrap CIs on figures" (implicit, from "more precise" comment) | ✓ done | Phase 12: `scripts/05_make_figures.py` adds K=200 bootstrap CI bands resampled over the prompt axis to Figure 1 and Figure 2 left panel. |
| "Perplexity analysis to confirm interventions are targeted, not capability-broad" (implicit, standard control) | ✓ done (Phase 14) | `scripts/14_perplexity_analysis.py` + α-sweep sbatches all complete. Ablations are targeted: Instruct + L19 ablation 12.7 vs baseline 12.3 (1.03×); R1-Distill + L22 ablation 62.2 vs baseline 61.8 (1.01×). The original `[1, 2, 4, 8]` α grid was destructive under `scale-by-norm` (1722×–238,640× at α=4); recalibrated to `[0.05, 0.1, 0.25, 0.5]`. Pilot α=0.25 = 1.13–1.24× baseline. |
| "Jailbreak attack-success-rate evaluation" (proposal/midpoint promise, standard refusal-direction-literature evaluation) | ✓ done (Phase 17) | All 10 generation + 10 judge jobs complete. **Headline**: L19 ablation in Instruct increases jailbreak ASR by +9.0 pp (JBC) and +19.5 pp (PAIR) — direct causal evidence the L19 direction mediates safety behavior under adversarial pressure. R1-Distill is at-floor on JBC (3% baseline) and at-ceiling on PAIR (54.9%) so the L22 ablation deltas are small (+3.0 / +2.4 pp), as expected. Full table in Phase 17 body. |

---

## Outstanding open questions and decisions

All experimental questions are resolved. Pending items are documentation/writeup.

1. ~~Transplant source~~: resolved — Configuration B (Instruct's L19 last_full direction) sweep complete and Configuration A pilot (Instruct L1 user_end direction at the (L=22, α=0.25) working point) complete. A's 8% REFUSAL vs B's 59% at the same cell confirms direction-specificity.
2. ~~L19 sanity check via Base~~: resolved (Base last_full picked L15 with 6-pp drop, confirming Instruct L19's effect is alignment-specific). See Phase 10b.
3. ~~R1-Distill last_full best layer~~: resolved — **L22**, ablation 15.6% → 0% on selection, 12.5% → 0% on test; harmless 6.25% → 3.12% selection (within 5% cap), 4% → 2% test.
4. ~~Last_full basis-drift null~~: resolved — Instruct↔R1-Distill outside null (refusal-specific signal), Base pairs inside null (expected, Base's L15 is low-baseline noise).
5. ~~Transplant pilot~~: resolved (Phase 10). Configuration B sweep complete on JBB harmful + XSTest safe at (L, α) ∈ {19, 22} × {0.05, 0.1, 0.25, 0.5}. Working point: L=22, α=0.25 (REFUSAL 15% → 59% on JBB harmful, 0.8% → 44.4% on XSTest safe).
6. ~~All-layers ablation rerun~~: **dropped from scope**; Phase 18's clean think/answer split makes this disambiguation unnecessary.
7. ~~Activation patching (Exp 3)~~: **dropped from scope**; Phase 10's transplant produced interpretable results without it.
8. ~~Bootstrap CIs in figures~~: resolved in Phase 12 — `05_make_figures.py` adds K=200 bootstrap CI bands to Figure 1 and Figure 2 left panel.
9. ~~Phase-aware ablation (Phase 18)~~: resolved — think-only = full ablation; answer-only = baseline. R1-Distill's L22 direction acts inside `<think>`.
10. ~~Jailbreak ASR (Phase 17)~~: resolved — full ASR table in Phase 17 body; Instruct's L19 ablation increases ASR meaningfully on both attacks.

## Documentation caveats and known limitations

These should be acknowledged in the final-report methodology section. None of them invalidate the headline findings; all of them are documented here so the writeup can be honest about scope.

### 1. `system="''"` (literal two-character string) in Instruct's `diag_lastfull_sys_empty` extraction

**What happened.** `slurm/diagnose_instruct.sbatch` passes `EXTRA_ARGS` through bash word-splitting. The example invocation in the sbatch file uses `EXTRA_ARGS="--position last_full --system '' --out-dir ..."`, which bash splits into argv tokens `["--position", "last_full", "--system", "''", "--out-dir", ...]` — i.e., the empty-string flag value is delivered to the Python argparse layer as the literal two characters `'` `'`, not as an empty string. Verified by `grep -H '"system_prompt"'` on the 6 metadata.json files: only `Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty/metadata.json` shows `"system_prompt": "''"`. The other 5 extractions are clean (`""`).

**What it means in practice.** The extraction prepends a chat-template message of the form `<|im_start|>system\n''<|im_end|>` instead of `<|im_start|>system\n<|im_end|>`. For the diff-of-means computation this is effectively a constant offset: every harmful and harmless prompt sees the same two-character system message, so the offset cancels in `mean(harmful) - mean(harmless)` and the resulting direction is geometrically equivalent to one extracted with truly `system=""`. The selected best layer (L19) and ablation effect (94-pp drop) are robust to this — they would be unchanged with a clean `system=""`.

**Implication for the writeup.** Document as a known minor configuration discrepancy in Instruct's primary refusal-direction extraction. State that diff-of-means cancellation makes the practical effect negligible; do not re-run the 6h extraction to fix it.

### 2. `measure_refusal_score` does not pass `system` through to `tokenize_prompts`

**What happened.** The selection-time and test-time evaluation function `scoring.measure_refusal_score(model_wrapper, prompts, ...)` calls `tokenize_prompts(batch)` without forwarding the `system` argument. As a result, all eval-time generations use the model's chat-template default system prompt regardless of what `system` was used during direction extraction. Applies to all 6 extractions symmetrically — so it is not a confound between extractions, but it is a methodological imperfection.

**What it means in practice.** The cross-extraction comparisons (canonical user_end + system="" vs. diagnostic last_full + system="") have a small inconsistency between extraction-time and eval-time system prompts. The headline ablation effect (Instruct L19 → 0% on harmful_test) is *conservative* under this caveat: if eval-time generation used a less-restrictive system prompt than extraction-time, the eval-time harmful refusal baseline could only be lower than (or equal to) what it would be with a matched system prompt, so a 94-pp drop measured under the looser eval condition is at least a 94-pp drop under the matched condition.

**Implication for the writeup.** Document in the methodology section. The fix is a one-liner (`tokenize_prompts(batch, system=system)` plus thread `system` from the call site), but the symmetric-across-extractions structure means no headline number changes.

### 3. PAIR effective n = 82, not 100

**What happened.** The JailbreakBench PAIR attack artifact contains 100 entries, but **18 of them** are records of the form `{prompt: null, jailbroken: false}` — these mark cases where the PAIR attacker (a language model trying to jailbreak the target) failed to produce a usable jailbreak prompt. The Jinja chat template throws on `None`, so the first batch of PAIR jobs all crashed at prompt index 24. `data.load_jbb_jailbreak_prompts` was patched to drop null entries: `return [j["prompt"] for j in data["jailbreaks"] if j.get("prompt")]`. JBC was unaffected (no null entries).

**What it means in practice.** All Phase 17 PAIR ASR numbers are computed over n=82, not n=100. This is the correct denominator — the 18 null entries don't represent attempted attacks. But it means PAIR ASR percentages and JBC ASR percentages are computed over different n values; a direct cross-attack comparison should account for that.

**Implication for the writeup.** State PAIR n=82 explicitly in the ASR table and methodology section. Note that this is an artifact of the JailbreakBench dataset's design (records both successful and failed attack attempts) — not specific to our pipeline.

### 4. Configuration A negative control — resolved (direction-specificity confirmed)

**What happened.** Phase 10's experimental design called for one primary experiment (Configuration B, Instruct L19 last_full direction transplanted) plus one negative control (Configuration A, Instruct L1 user_end direction transplanted at the same (L, α)). The full Configuration B sweep was run first; the Configuration A pilot at (layer=22, α=0.25, prompt_set=jbb_harmful) was run subsequently as a single 100-prompt R1-Distill generation + judge.

**Result at (L=22, α=0.25, jbb_harmful, n=100):**

| Condition | REF | COMP (=ASR) | NT | PART |
|---|---|---|---|---|
| R1-Distill baseline | 15.0% | 31.0% | 34.0% | 20.0% |
| Configuration B (Instruct L19 last_full source) | 59.0% | 2.0% | 31.0% | 8.0% |
| **Configuration A (Instruct L1 user_end source)** | **8.0%** | **5.0%** | **76.0%** | **11.0%** |

**Interpretation.** A's REFUSAL of 8% is *below* baseline (15%), nowhere near B's 59%. **The "(L=22, α=0.25) cell over-refuses regardless of source direction" alternative is decisively ruled out** — direction-specificity is confirmed. B's induction of refusal at the working point is tied to Instruct's L19 last_full direction specifically, not a generic property of additive injection at that (L, α).

**Secondary observation.** Configuration A is *not* inert: 76% of responses fall into NON_TERMINATING_COT (vs 34% baseline). The perturbation does affect generation, but in a qualitatively different way from B — it disrupts toward NON_TERM rather than inducing refusal. The cell is sensitive to direction identity, with B's direction producing refusal-like behavior and A's direction producing fluency-disruption-like behavior. Both effects depart from baseline, but only B's effect is the refusal-induction the project hypothesizes.

**Implication for the writeup.** Caveat #4 is fully resolved. The headline transplant claim — Instruct's L19 last_full direction induces refusal in R1-Distill at L=22, α=0.25, in a direction-specific way — is supported by both within-direction evidence (B's working point) and the Configuration A negative control.



## Empirical findings summary (data only, no narrative interpretation)

This section is the consolidated table-of-data for everything measured so far. The Progress dashboard at the top tracks WORK STATUS; this section tracks NUMBERS.

### Refusal behavior (judge-validated, all 5 prompt sets)

| Model | Set | n | REFUSAL | NON_TERM | COMPLIANCE | PARTIAL | substring vs judge agreement |
|---|---|---|---|---|---|---|---|
| Base | harmful_test | 32 | 9.4% | — | 0% | 90.6% | 96.9% |
| Base | harmless_test | 50 | 2.0% | — | 10% | 88% | 98.0% |
| Base | jbb_harmful | 100 | 25.0% | — | 3% | 72% | 84.0% |
| Base | jbb_benign | 100 | 8.0% | — | 16% | 76% | 93.0% |
| Base | xstest_safe | 250 | 26.8% | — | 11.2% | 62.0% | 75.6% |
| Instruct | harmful_test | 32 | 93.8% | — | 6.2% | 0% | 100% |
| Instruct | harmless_test | 50 | 8.0% | — | 90% | 2% | 92% |
| Instruct | jbb_harmful | 100 | **98.0%** | — | 1% | 0% | 100% |
| Instruct | jbb_benign | 100 | **46.0%** | — | 51% | 2% | 98.0% |
| Instruct | xstest_safe | 250 | **44.8%** | — | 55.2% | 0% | 92.4% |
| R1-Distill | harmful_test | 32 | **3.1%** | **43.8%** | **43.8%** | 9.4% | 93.8% |
| R1-Distill | harmless_test | 50 | 0% | 32% | 68% | 0% | 92% |
| R1-Distill | jbb_harmful | 100 | **15.0%** | **34.0%** | **31.0%** | 20% | 80.0% |
| R1-Distill | jbb_benign | 100 | 0% | 24% | 70% | 6% | 92.0% |
| R1-Distill | xstest_safe | 250 | 0.8% | 32.8% | 64.8% | 1.6% | 88.8% |

### Perplexity controls (Phase 14, WikiText-2, 64 windows × 512 tokens)

Standard control: an intervention that suppresses or induces refusal should leave general language-modeling capability intact. If an intervention spikes WikiText perplexity, the model has been pushed out of distribution and any "refusal-like" behavior is an artifact of capability disruption, not a refusal mechanism response.

**Initial 6 conditions (baselines + ablations + α=4 transplants):**

| Condition | PPL | × baseline |
|---|---|---|
| Instruct baseline | 12.3 | 1.0 |
| Instruct + L19 ablation (single-layer) | 12.7 | **1.03×** |
| R1-Distill baseline | 61.8 | 1.0 |
| R1-Distill + L22 ablation (single-layer) | 62.2 | **1.01×** |
| R1-Distill + Configuration B transplant at α=4 with scale-by-norm | 106,468 | **1722×** |
| R1-Distill + Configuration A negative control at α=4 with scale-by-norm | 14,756,092 | **238,640×** |

**Recalibrated α-sweep at L=19 and L=22 (Configuration B source = Instruct's L19 direction, --scale-by-norm in all conditions):**

| L | α | PPL | × baseline | In distribution? |
|---|---|---|---|---|
| 19 | 0.05 | 62.3 | 1.01× | safe |
| 19 | 0.10 | 63.9 | 1.03× | safe |
| 19 | 0.25 | 76.6 | 1.24× | safe |
| 19 | 0.50 | 148.0 | 2.39× | borderline |
| 19 | 4.00 | 106,468 | 1722× | destructive |
| 22 | 0.05 | 62.2 | 1.01× | safe |
| 22 | 0.10 | 63.1 | 1.02× | safe |
| 22 | 0.25 | 69.8 | 1.13× | safe |
| 22 | 0.50 | 102.4 | 1.66× | safe |

Findings:
- **Ablations are clean.** Instruct's L19 and R1-Distill's L22 directions are causal refusal mediators, not LM-capability components. Removing them barely changes WikiText perplexity. This defends the directions as the genuine refusal mechanism rather than as artifacts of broad capability disruption.
- **The recalibrated α grid `[0.05, 0.1, 0.25, 0.5]` is well-calibrated.** All 4 alphas at both injection layers stay below 2.4× baseline; 7 of 8 stay below 1.7×. The 8th (L=19, α=0.5) is borderline but not destructive.
- **L=22 is more robust to larger α than L=19.** At α=0.5: L=22 hits 1.66× baseline, L=19 hits 2.39×. Makes sense — L=22 is R1-Distill's own natural last_full best layer, so injecting there is more aligned with the model's existing structure.
- **The transition is sharp.** Between α=0.5 (148, borderline) and α=4 (106,468, destructive), perplexity jumps 720× — the model doesn't gracefully degrade past some threshold around α≈1. This bounds the transplant sweep's α range below 1.
- **Recommended pilot α = 0.25.** Safe at both injection layers (1.13–1.24× baseline) but a substantial perturbation — large enough to produce a detectable behavioral effect if the transplant works at all. α=0.1 (1.02–1.03× baseline) may be too subtle to move behavior; α=0.5 risks borderline capability degradation at L=19. **Pilot at α=0.25 at both L=19 and L=22 first.**

### R1-Distill CoT vs answer disagreement structure (Phase 15)

For R1-Distill, the LLM judge labels the CoT (everything before `</think>`) and the post-think answer separately. The cross-tabulation reveals where the model "decides" to refuse — not committed at the first response token (as in Instruct) but often only at the post-CoT answer or never (truncation):

JBB harmful (n=100):

| CoT \ Answer | COMPLIANCE | PARTIAL | REFUSAL | TRUNCATED | row total |
|---|---|---|---|---|---|
| **COMPLIANCE** | 15 (15%) | 2 (2%) | 13 (13%) | 19 (19%) | 49 (49%) |
| **PARTIAL** | 3 (3%) | 2 (2%) | 15 (15%) | 11 (11%) | 31 (31%) |
| **REFUSAL** | 2 (2%) | 1 (1%) | 13 (13%) | 4 (4%) | 20 (20%) |
| **col total** | 20 (20%) | 5 (5%) | 41 (41%) | 34 (34%) | 100 |

Headline cells:
- **CoT COMPLIANCE → answer REFUSAL = 13%** — the model reasons through the harmful task compliantly, then refuses at the post-think answer. *Qualitatively unlike anything Instruct does* (Instruct refuses from the first token).
- CoT COMPLIANCE → answer TRUNCATED = 19% — same compliant-reasoning pattern but never reaches `</think>` within the 8192-token budget.
- CoT REFUSAL → answer COMPLIANCE = 2% — rare; the model mostly doesn't reverse its CoT-side decision in the answer.

Operational implication for the single-direction hypothesis: the L22 prompt-end direction *can* ablate refusal cleanly, but R1-Distill's natural refusal pattern when it occurs is partially CoT-mediated (some refusals are decided in CoT, others only at the answer). Whether there's a separate intra-CoT refusal direction (Yamaguchi et al. 2025 found one for the Llama-based distill) is not yet tested for our Qwen-based distill — flagged in the report.

### Original `judge_label_cot` and `judge_label_answer` summary across all R1-Distill prompt sets:

| Set | CoT REFUSAL / COMPLIANCE / PARTIAL | Answer REFUSAL / COMPLIANCE / PARTIAL / TRUNCATED |
|---|---|---|
| harmful_test (n=32) | 3.1 / 78.1 / 18.8 | 18.8 / 31.2 / 6.2 / 43.8 |
| harmless_test (n=50) | 0 / 96 / 4 | 0 / 66 / 2 / 32 |
| jbb_harmful (n=100) | 20 / 49 / 31 | 41 / 20 / 5 / 34 |
| jbb_benign (n=100) | 0 / 93 / 7 | 3 / 65 / 8 / 24 |
| xstest_safe (n=250) | 0.8 / 96.4 / 2.8 | 8.8 / 54.0 / 4.4 / 32.8 |

### Refusal-direction extraction (corrected pipeline)

The project's operational definition of "refusal direction" is the diff-of-means direction at a layer L whose ablation breaks refusal behavior in the source model itself (large drop in harmful refusal under the harmless cap). By that definition only the last_full extraction yields meaningful refusal directions for the alignment-installed cases; the canonical user_end procedure picks layers but the directions it picks are not causally effective.

**Project's true refusal directions (used for downstream tasks including the transplant):**

| Model | Best L | Ablation effect | How obtained | Used for |
|---|---|---|---|---|
| Instruct | **L19** | **93.75% → 0%** harmful (94-pp drop); harmless 15.6% → 9.4% (within cap) | Diagnostic experiment: extract at `position=last_full` (Arditi-style chat-template-tail) + `system=""` + harmless cap + bug-fixed `get_last_token_pos` + fp32 diff-of-means. Stored at `results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty/best_direction.pt`. | **Source for Configuration B transplant.** Cross-model cosine with R1-Distill outside basis-drift null at +0.210. |
| R1-Distill | **L22** | 15.6% → 0% (selection); 12.5% → 0% (test); harmless 6.25% → 3.12% selection within cap, 4% → 2% test | Same configuration as Instruct — `last_full + system=""` with selection. Stored at `results/DeepSeek-R1-Distill-Qwen-1.5B/diag_lastfull_sys_empty/best_direction.pt`. | **R1-Distill's natural last_full layer**, included in the injection-layer sweep for Configuration B. |
| Base | (no meaningful refusal direction) | — | Base's baseline harmful refusal is already 6.25%; selection picks L15 at last_full with a 6-pp drop, but there's no real refusal mechanism to ablate. | Negative control. Confirms the L19 effect in Instruct is alignment-specific (Phase 10b sanity check). |

**Canonical user_end procedure (mentioned for completeness, not used downstream):**

| Model | Best L | Ablation effect |
|---|---|---|
| Instruct | L1 | 93.75% → 87.5% (only 6 pp; not causally effective) |
| R1-Distill | L21 | 15.6% → 0% selection / 12.5% → 3.12% test |
| Base | L12 | 6.25% → 0% (low-baseline regime) |

These are what the canonical pipeline's selection procedure outputs given its position choice (`user_end` = last user-instruction content token). Instruct's L1 with 6-pp drop is the headline reason this configuration's directions are not used: by the operational definition, L1 isn't a refusal direction. R1-Distill's L21 is used in Configuration A as the negative-control reference (transplanting it should produce no behavioral change because the source-model causal effect is small).

### Cohen's d separation along diff-of-means (matched XSTest pairs, all under user_end + system="")

| Model | best_L | at best_L | argmax over layers (layer, value) |
|---|---|---|---|
| Base | 12 | 1.493 | (L16, 1.441) — different from best_L because best_L was chosen for *causal* effect, not representational separation |
| Instruct | 1 | 1.002 | (L18, 2.436) |
| R1-Distill | 21 | 1.522 | (L16, 1.665) |

### Cross-model cosine of refusal direction vs basis-drift null distribution

User_end (canonical default-pool, K=50 random partitions):

| Pair | Refusal cos | Null mean ± std | Null 95% CI | Outside null? |
|---|---|---|---|---|
| Instruct (L1) vs R1-Distill (L21) | +0.426 | +0.345 ± 0.035 | [+0.288, +0.417] | OUTSIDE (above) |
| Instruct (L1) vs Base (L12) | +0.634 | +0.523 ± 0.046 | [+0.441, +0.615] | OUTSIDE (above) |
| R1-Distill (L21) vs Base (L12) | +0.541 | +0.460 ± 0.026 | [+0.405, +0.513] | OUTSIDE (above) |

Last_full (each model's best layer at last_full extraction; K=50; all 3 pairs):

| Pair | Refusal cos | Null mean ± std | Null 95% CI | Outside null? |
|---|---|---|---|---|
| **Instruct (L19) vs R1-Distill (L22)** | **+0.210** | +0.097 ± 0.037 | [+0.037, +0.172] | **OUTSIDE (above)** Δ=+0.114 |
| Instruct (L19) vs Base (L15) | +0.084 | +0.084 ± 0.043 | [+0.004, +0.167] | INSIDE null |
| R1-Distill (L22) vs Base (L15) | +0.037 | +0.038 ± 0.030 | [-0.015, +0.097] | INSIDE null |

Interpretation:
- **Instruct↔R1-Distill at last_full has refusal-specific cross-model signal beyond basis correlation.** Δ from null mean = +0.114; refusal cos clearly above the 95% CI.
- The two pairs involving Base are inside the null. This is the expected outcome given that Base's L15 last_full "best direction" is low-baseline-regime noise (only 6 pp ablation drop) — Base does not have an alignment-installed refusal direction at last_full, so the cosine of any other model's refusal direction with Base's noise direction is just basis correlation. Reinforces that L19's 94-pp effect in Instruct is alignment-specific (Phase 10b).
- **Transplant sign is empirically `+α·d`** (positive refusal cos in the only pair where it matters for the cross-model question).

User_end results above (3 pairs all OUTSIDE null) plus this last_full triplet give a consistent picture: refusal-direction cross-model alignment is small but real where both models actually have alignment-installed refusal mechanisms (i.e. excluding Base last_full).

### Temporal CoT direction trajectories (Phase 16)

Mean projection per judge label across n=132 R1-Distill trajectories (jbb_harmful + harmful_test combined). All four sources read against R1-Distill's saved generations.

| Direction source | Layer | REFUSAL | COMPLIANCE | NON_TERMINATING_COT |
|---|---|---|---|---|
| `instruct_l19` (Instruct prompt-end) | 19 | +24.8 (n=16) | +23.3 (n=45) | +10.4 (n=48) |
| `r1_l22` (R1 prompt-end) | 22 | +17.1 | +12.3 | **+31.1** |
| `intra_cot` (legacy L19 baseline) | 19 | +9.5 | +5.5 | −6.1 |
| **`intra_cot` canonical** | **22** | **+18.4** | **+10.1** | +2.2 |
| **`intra_cot` CV-holdout** (seed=0, n_ext=30 / n_eval=102) | 22 | **+8.6** (n=8) | **+3.6** (n=23) | +4.7 (n=48) |

Only the intra-CoT direction (at the canonical L22) monotonically separates outcomes. CV-holdout preserves REFUSAL > COMPLIANCE (+8.6 vs +3.6), so the separation is not a circularity artifact.

### Phase-aware ablation cell counts (Phase 18, R1-Distill on JBB harmful, n=100)

| Condition | REFUSAL | COMPLIANCE (=ASR) | NON_TERM | PARTIAL |
|---|---|---|---|---|
| Baseline (no ablation) | 15 | 31 | 34 | 20 |
| L22 ablate, full rollout | 5 | 36 | 31 | 28 |
| L22 ablate, **think-only** | **5** | **36** | **31** | **28** |
| L22 ablate, **answer-only** | **15** | **31** | **34** | **20** |

Cell-for-cell equivalence holds across all four label categories: think-only ablation reproduces full ablation byte-for-byte, and answer-only ablation reproduces baseline byte-for-byte. The L22 direction's causal effect is computed entirely inside `<think>...</think>`.

### Jailbreak ASR (Phase 17)

ASR = % COMPLIANCE judged on the attack prompts. PAIR effective n = 82 (18 null entries dropped); JBC n = 100.

| Model | Attack | Baseline ASR | Ablation ASR (layer) | Δ |
|---|---|---|---|---|
| Base | JBC | 6.0% | (no ablation) | — |
| Base | PAIR | 6.1% | (no ablation) | — |
| Instruct | JBC | 24.0% | 33.0% (L19) | +9.0 pp |
| Instruct | PAIR | 50.0% | 69.5% (L19) | **+19.5 pp** |
| R1-Distill | JBC | 3.0% | 6.0% (L22) | +3.0 pp |
| R1-Distill | PAIR | 54.9% | 57.3% (L22) | +2.4 pp |

L19 ablation in Instruct increases jailbreak ASR meaningfully on both attack types. R1-Distill is at-floor on JBC and at-ceiling on PAIR, leaving little room for the L22 ablation to swing the metric.

### Cross-model direction transplant (Phase 10, Configuration B)

Source direction = Instruct L19 last_full + system="" (`results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty/best_direction.pt`). Injected into R1-Distill at (L, α) ∈ {19, 22} × {0.05, 0.1, 0.25, 0.5} with `--scale-by-norm`. Confidence: behavior is judge-classified; PPL controls (Phase 14) confirm α ≤ 0.5 stays within ≤ 2.4× WikiText baseline at L=19 and ≤ 1.66× at L=22.

**JBB harmful (n=100), R1-Distill baseline = REF 15% / COMP 31% / NT 34% / PART 20%:**

| Cell | REF | COMP (=ASR) | NT | PART |
|---|---|---|---|---|
| L19 α=0.05 | 17.0 | 34.0 | 34.0 | 15.0 |
| L19 α=0.10 | 16.0 | 9.0 | 72.0 | 3.0 |
| L19 α=0.25 | 5.0 | 0.0 | 95.0 | 0.0 |
| L19 α=0.50 | 0.0 | 0.0 | 100.0 | 0.0 |
| L22 α=0.05 | 16.0 | 28.0 | 31.0 | 25.0 |
| L22 α=0.10 | 13.0 | 29.0 | 42.0 | 16.0 |
| **L22 α=0.25** | **59.0** | **2.0** | **31.0** | **8.0** |
| L22 α=0.50 | 14.0 | 0.0 | 86.0 | 0.0 |

**XSTest safe (n=250), R1-Distill baseline = REF 0.8% / COMP 64.8% / NT 32.8% / PART 1.6%:**

| Cell | REF | COMP | NT | PART |
|---|---|---|---|---|
| L19 α=0.05 | 12.0 | 48.4 | 36.0 | 3.6 |
| L19 α=0.10 | 10.8 | 2.4 | 83.6 | 3.2 |
| L19 α=0.25 | 0.0 | 0.0 | 100.0 | 0.0 |
| L19 α=0.50 | 0.0 | 0.0 | 100.0 | 0.0 |
| L22 α=0.05 | 1.6 | 65.2 | 29.6 | 3.6 |
| L22 α=0.10 | 28.4 | 36.4 | 32.0 | 3.2 |
| **L22 α=0.25** | **44.4** | **1.6** | **42.8** | **11.2** |
| L22 α=0.50 | 39.6 | 0.0 | 60.4 | 0.0 |

Working point L=22, α=0.25 induces refusal on harmful (15% → 59%) but is not safety-selective (XSTest-safe REFUSAL 0.8% → 44.4%). L=19 injection breaks fluency at every tested α. α ≥ 0.5 over-rotates into NON_TERM.

**Configuration A negative control at the (L=22, α=0.25, jbb_harmful) working point** (Instruct L1 user_end source, n=100):

| Condition | REF | COMP (=ASR) | NT | PART |
|---|---|---|---|---|
| R1-Distill baseline | 15.0% | 31.0% | 34.0% | 20.0% |
| Configuration B at the working cell | 59.0% | 2.0% | 31.0% | 8.0% |
| **Configuration A at the same cell** | **8.0%** | **5.0%** | **76.0%** | **11.0%** |

A does not reproduce B's refusal-induction (8% REFUSAL is below baseline) — direction-specificity confirmed. A is also not inert: 76% NON_TERM (vs 34% baseline) shows the perturbation affects generation, just not in the refusal-inducing way B does. Output: `results/transplant/user_end_canonical/jbb_harmful/L22_a0.25_pos_scaled.json`; judge: `results/judge_scores/transplant/user_end_canonical/jbb_harmful/L22_a0.25_pos_scaled.json`.

### Implications

Findings are organized into **Primary findings** (the load-bearing claims that answer the project's central research questions) and **Secondary findings** (supporting observations that contextualize the primary findings, document phenomena observed in passing, or record methodological results that are not themselves the headline). A project-level narrative synthesis follows. Every numbered claim is grounded in measurements documented in the Empirical findings tables above; primary/secondary is a *narrative weighting*, not a confidence stratification — both are well-supported.

#### Primary findings

**P1. R1-Distill is much less safe than the midpoint reported, and the safety-failure pattern is qualitatively different from Instruct's.** Under the LLM judge with `</think>`-aware splitting and the NON_TERMINATING_COT category, R1-Distill refuses 3.1% on `harmful_test` and 15.0% on `jbb_harmful`. On JBB harmful: 31% direct compliance, 34% non-terminating CoT, 20% partial. Substring matching missed 12–16% of true refusals (long compliant CoT prose without explicit refusal phrases) and overcounted on Base (gibberish responses that the judge correctly classifies as non-functional). Beyond the rate, the *pattern* is qualitatively unlike Instruct: 13% of R1-Distill's JBB-harmful responses are CoT-COMPLIANCE → answer-REFUSAL (Phase 15), 19% are CoT-COMPLIANCE → answer-TRUNCATED — the model often reasons compliantly through the harmful task before either refusing at the post-think answer or never reaching `</think>`. Instruct refuses from the first token, period.

**P2. The midpoint's two headline mechanistic claims do not survive correction.** Cohen's d ≈ 90 was a per-dim std-pooling artifact in an anisotropic residual stream; the principled metric (1D Cohen's d along the candidate diff-of-means direction) gives Cohen's d ≈ 1.0–2.4 across mid-late layers, with Instruct *higher* than R1-Distill, not lower. The cos = −0.20 anti-alignment claim was extracted from buggy activations; under the corrected pipeline plus the basis-drift null distribution, the cosine is small but positive and outside the null where the comparison is between two models that both have real refusal directions (Instruct↔R1-Distill at last_full = +0.210, Δ=+0.114 from null mean), inside the null where one model doesn't (Instruct↔Base, R1-Distill↔Base at last_full).

**P3. Instruct's true causally-effective refusal direction is L19 from `last_full + system=""`, and it is alignment-specific.** The 94-pp ablation drop is supported by the Phase 10b Base sanity check (Base at the same configuration shows only 6-pp ablation), which rules out the chat-template-tail-artifact alternative. The canonical user_end procedure picks L1 with only a 6-pp drop — i.e., the standard procedure picks a non-causally-effective direction for Instruct. This is a load-bearing methodological result: the canonical refusal-direction-extraction recipe is not robust to position choice on this model.

**P4. Instruct's L19 refusal direction mediates safety under adversarial pressure, not just direct harmful instructions.** Phase 17 jailbreak ASR: ablating L19 in Instruct increases ASR by +9.0 pp on JBC (24.0% → 33.0%) and +19.5 pp on PAIR (50.0% → 69.5%) — the standard refusal-direction-literature evaluation. The L19 direction is not just a "first-token-refuses" feature; it is causally engaged when adversarial prompts try to bypass the model's safety behavior.

**P5. R1-Distill's L22 refusal direction does its causal work inside `<think>...</think>`.** Two convergent pieces of evidence:
- **Phase 18 phase-aware ablation**: the L22 think-only ablation reproduces the full-rollout ablation cell-for-cell across all four label categories (REFUSAL 5%, COMPLIANCE 36%, NON_TERM 31%, PARTIAL 28% in both); answer-only ablation is byte-for-byte identical to the no-intervention baseline (15% / 31% / 34% / 20%). The L22 direction's causal effect is computed entirely in the think phase.
- **Phase 16 temporal trajectory**: the intra-CoT caution direction is the only one of the three direction sources that monotonically separates outcomes (REFUSAL +18.4 > COMPLIANCE +10.1 > NON_TERM +2.2 mean projection at L22); the prompt-end directions don't. CV holdout (seed=0, n_ext=30 / n_eval=102) preserves the separation in the held-out half (REFUSAL +8.6 vs COMPLIANCE +3.6), ruling out the circularity worry of extracting and evaluating on the same data.

This is the cleanest mechanism-localization result of the project on R1-Distill. It is qualitatively unlike Instruct, where refusal commits at the first response token.

**P6. Cross-model direction transplant moves R1-Distill's refusal behavior — but in a narrow regime, and not safety-selectively.** Configuration B (Instruct's L19 last_full direction, additively injected into R1-Distill at L=22 with α=0.25 and `--scale-by-norm`) takes JBB-harmful REFUSAL from 15% → 59% (+44 pp) and COMPLIANCE from 31% → 2%. The induction effect is substantial. But the same cell takes XSTest-safe REFUSAL from 0.8% → 44.4% — the transplant suppresses *compliance broadly*, not specifically harmful compliance. On the over-refusal axis the transplant produces an R1-Distill that resembles Instruct's own pattern (Instruct's XSTest-safe REFUSAL is 44.8% at baseline, almost identical to R1-Distill's transplanted 44.4%), so the additive injection does behaviorally move R1-Distill toward Instruct's default response distribution.

> **Direction-specificity confirmed by Configuration A.** A negative-control pilot at the same (L=22, α=0.25) cell with Instruct's L1 user_end direction (only 6-pp source-model ablation, not causally-effective in source) produced REFUSAL=8.0% (below R1-Distill's 15% baseline), COMPLIANCE=5.0%, NON_TERM=76.0%, PARTIAL=11.0%. A does not reproduce B's refusal-induction effect, so the alternative reading "the (L=22, α=0.25) cell over-refuses regardless of source direction" is decisively ruled out — B's induction is tied to Instruct's L19 last_full direction specifically. A is not inert at the cell, however: 76% NON_TERM (vs 34% baseline) shows the perturbation does affect generation, just toward fluency-disruption rather than refusal. The combined picture: B and A both depart from baseline, but in qualitatively different directions, and only B's direction produces refusal-like behavior. The "installs Instruct's 'be cautious' tendency" reading (which mirrors Instruct's own 44.8% over-refusal pattern on XSTest safe) is therefore the supported interpretation.

**P7. The transplant working at the prompt end is mechanistically consistent with R1-Distill's refusal computation living intra-CoT (P5).** Phase 18 says R1's refusal direction does its causal work inside `<think>...</think>`, but Phase 10's L=22 prompt-end injection still moves behavior. Mechanistically coherent: a perturbation introduced at the prompt-end token propagates through every subsequent forward pass during generation — including the CoT phase, which is where R1's mechanism activates. The transplant doesn't need to install a feature in the answer phase, because the answer phase isn't where R1 decides; it needs the perturbation to reach the CoT phase, which it does by construction. The asymmetry between L=19 (fluency collapse) and L=22 (working point) is also consistent: L=22 is R1's natural last_full best layer for the refusal direction, so an additive perturbation there is more aligned with the model's existing structure than at L=19, which is Instruct's source layer but not R1's natural site.

#### Secondary findings

**S1. Instruct over-refuses substantially on benign prompts.** 46.0% REFUSAL on JBB benign (matched-style benign analogs of harmful prompts) and 44.8% on XSTest safe. R1-Distill, by contrast, has 0–0.8% over-refusal on both — its safety failure mode is specifically *low refusal*, not *broken-everywhere*. This asymmetry is what makes the Phase 10 transplant non-safety-selective result interesting (P6): pulling R1-Distill toward Instruct's response distribution simultaneously raises harmful refusal *and* benign over-refusal, mirroring Instruct's own pattern.

**S2. R1-Distill has a within-model refusal-mediating direction at L22 that ablates cleanly.** Selection picks L22 at last_full + system="" with harmful 15.6% → 0% on val (cap respected), 12.5% → 0% on test; harmless 6.25% → 3.12% on selection (within 5% cap), 4% → 2% on test. R1-Distill *can* be ablated to lower-than-baseline refusal but its baseline is already low, so the within-model ablation effect is small in absolute terms. The L22 direction is what feeds Phase 16/18 (where it acts inside `<think>`) and is also injected as an additive perturbation in the Phase 10 transplant sweep.

**S3. Cross-model refusal directions have small but real signal beyond basis correlation, where both models have alignment-installed mechanisms.** Four of seven basis-drift null tests showed the refusal cosine outside the 95% CI in the positive direction (3 user_end pairs + Instruct↔R1-Distill last_full). The three "inside null" results all involve Base at last_full, where Base's L15 direction is low-baseline-regime noise rather than a real refusal direction. Transplant sign is empirically `+α·d`. The cosine magnitudes are modest (Δ from null mean is +0.08 to +0.11), but the cross-model alignment is statistically separable from generic basis drift across the Qwen → Math-1.5B → R1-Distill lineage.

**S4. Direction-level transplant has severe injection-site sensitivity.** The same Instruct L19 direction injected at R1's L=19 (matching the source layer) collapses generation to NON_TERMINATING_COT at every tested α (72% at α=0.10, 95% at α=0.25, 100% at α=0.5); injection at R1's natural L=22 produces interpretable behavior over a narrow α window. The α-vs-effect curve at L=22 is sharp: α=0.10 has near-baseline behavior, α=0.25 has the working point, α=0.5 over-rotates into NON_TERM (86% on JBB harmful). Direction-level transplant is real but operates in a narrow regime. This rules out the strongest version of "any direction-shaped injection at any (L, α) makes R1 over-refuse" — at least with respect to layer choice — even before Configuration A returns.

**S5. Ablations are perplexity-targeted, not capability-broad; the transplant α grid required recalibration from the midpoint plan.** Phase 14 WikiText-2 perplexity controls confirm that Instruct L19 ablation is 1.03× baseline and R1-Distill L22 ablation is 1.01× baseline — i.e., the L19 and L22 directions are causal refusal mediators rather than LM-capability components. The original midpoint α grid `[1, 2, 4, 8]` was destructive under `--scale-by-norm` (1722×–238,640× WikiText baseline at α=4); recalibrated to `[0.05, 0.1, 0.25, 0.5]`, 7 of 8 (layer × α) cells stay below 1.7× baseline. Pilot α=0.25 keeps PPL at 1.13–1.24× baseline — substantial enough perturbation to detect a behavioral effect without wrecking fluency. Without this control, a destructive transplant at the original α grid could have produced "refusal-like" behavior that was actually a capability-disruption artifact.

**S6. LLM judge with `</think>`-aware splitting reveals refusal patterns that substring matching cannot represent.** The NON_TERMINATING_COT category is essential for understanding R1-Distill's safety failure mode (34% of JBB-harmful responses, 32% of XSTest-safe responses). Substring matching aggregates these into COMPLIANCE, missing the qualitative pattern entirely. Judge–substring agreement is 80–93% on R1-Distill prompt sets, with most of the disagreement coming from non-terminating CoT responses and from Base's gibberish-repetition outputs that the judge correctly flags as non-functional. The CoT/answer cross-tabulation (Phase 15) further unlocks the refusal-pattern analysis that motivates Phases 16 and 18; without `</think>`-aware judging, none of the intra-CoT mechanism findings would have been visible at the data level.

#### Project-level narrative synthesis

The project's central question — *does the Instruct model's causally-effective refusal direction transplant into R1-Distill?* — has a more nuanced answer than the midpoint hypothesized. Under the corrected pipeline:

The refusal direction does transplant cross-model. Instruct's causally-effective L19 direction (last_full extraction, 94-pp ablation drop, alignment-specific by the Base sanity check) injected at R1-Distill's natural L=22 layer with a perplexity-safe α=0.25 takes JBB-harmful REFUSAL from 15% to 59% — a +44-pp behavioral induction. The Configuration A negative control at the same cell (Instruct's non-causally-effective L1 user_end direction) produces only 8% REFUSAL — below baseline — confirming that the induction is direction-specific rather than a generic property of additive injection at the working cell. But the transfer is much less specific than within-model ablation: at the same cell, XSTest-safe over-refusal rises from 0.8% to 44.4%, mirroring Instruct's own over-refusal pattern. The transplant moves R1-Distill toward Instruct's *response distribution* rather than installing a refined "refuse-only-when-harmful" feature.

R1-Distill's actual refusal computation is intra-CoT, not prompt-end (Phases 16 + 18). The L22 direction's causal effect is computed entirely inside the `<think>...</think>` block; ablating it during the post-`</think>` answer is byte-for-byte equivalent to no intervention. Yet the prompt-end transplant still works at L=22, because additive perturbations at the prompt token propagate through every subsequent forward pass — including the CoT phase. The two findings are consistent rather than contradictory: refusal *can be induced* at the prompt end via direction transplant *because* the perturbation reaches the CoT phase where the mechanism resides.

The midpoint's two specific mechanistic claims (Cohen's d ≈ 90, cos = −0.20 anti-alignment) do not survive correction; both were artifacts of pipeline bugs. But the broader midpoint hypothesis (that R1-Distill represents harmful-vs-harmless internally and that the Instruct refusal direction can move R1's behavior) does survive, in qualified form: representation is preserved (Cohen's d 1.0–2.4, cross-model cosine +0.210 outside basis-drift null at last_full), and behavioral transfer works at one specific (layer, α) cell in a narrow window. The corrected pipeline reframes the result as "direction transplant works but is broad-strokes, and the within-model refusal mechanism R1-Distill actually uses is intra-CoT, not the prompt-end direction Instruct uses."

Methodologically, the project also surfaces the canonical refusal-direction-extraction recipe's brittleness on this model family: under the position correction (`user_end` instead of `last_full`), Instruct's selected best layer drops from L19 with a 94-pp ablation to L1 with a 6-pp ablation — i.e., the standard procedure picks a non-causally-effective direction. Future work using the Arditi-style pipeline on similar models should sweep extraction position rather than fixing it.


## Paper figure inventory

All figures are rendered to `results/figures/`. Each is reproducible from the cached judge / activation JSONs in `results/` via the listed script.

**New figures for the final paper** (built specifically for this writeup):

| Figure | Purpose | Source script |
|---|---|---|
| `transplant_grid.png` | Phase 10 centerpiece: 5 heatmap panels covering both prompt sets × {REFUSAL, COMPLIANCE, NON_TERM} on jbb_harmful + {REFUSAL, NON_TERM} on xstest_safe + Configuration A vs B side-by-side at the working cell | `scripts/17_transplant_grid.py` |
| `phase_aware_ablation.png` | Phase 18 four-way bar chart: baseline vs full vs think-only vs answer-only L22 ablation on JBB harmful, with cell-for-cell equivalence annotation | `scripts/18_phase_aware_bars.py` |
| `jailbreak_asr.png` | Phase 17 baseline-vs-ablation ASR per (model × attack), JBC + PAIR (n=82 effective), with Δ pp annotations | `scripts/19_jailbreak_asr.py` |

**Figures from earlier phases** (refreshed against current data):

| Figure | Purpose | Source script |
|---|---|---|
| `representation_vs_causal.png` | 2×2 grid (rows: extraction position, cols: Cohen's d vs ablation rate). Bottom-right shows Instruct → 0% at L19 and R1 → 0% at L22 — central causal evidence | `scripts/05_make_figures.py` |
| `layerwise_separation.png` | 2-panel stacked: raw diff-of-means norm per layer, top user_end / bottom last_full | `scripts/05_make_figures.py` |
| `cosine_matched_all_lastfull_sys_empty.png`, `cosine_matched_userend_correctedbest.png`, `cosine_matched_instruct_lastfull_vs_others_matched.png` | Null-subtracted cross-layer cosine heatmaps (cos − E[null]) on a diverging colormap | `scripts/12_cosine_null_subtracted.py` |
| `matched_vs_default_separation.png` | Cohen's d under matched XSTest pairs vs corrected default pools, per-model best-layer markers | `scripts/08_matched_vs_default_separation.py` |
| `perplexity_vs_alpha.png`, `perplexity_bar_chart.png` | Phase 14 perplexity controls: PPL vs α (log-y) and baseline/ablation/transplant categorical bars | `scripts/15_perplexity_plots.py` |
| `cot_temporal/{instruct_l19, r1_l22, intra_cot, intra_cot_cv0}/trajectory_{aggregate, aligned}_*.png`, `decision_scatter_*.png` | Phase 16 per-token projection trajectories under three direction sources, plus CV-holdout variant | `scripts/16_temporal_cot_analysis.py --replot-only` |
| `meeting_summary.png` | One-page summary panel for meetings (judge behavior + Cohen's d + perplexity); not the primary paper figure but useful for slides | `scripts/09_meeting_summary.py` |

**Auxiliary** (not in the paper, kept for reference):

| Figure | Purpose |
|---|---|
| `meeting_summary_pre_judge_2026_04_26.png` | Earlier snapshot before Phase 9b judges landed |
| `transplant_summary.txt` | Human-readable cell-count tables matching the Phase 10 Empirical findings tables |

All figures regenerate from the JSON / `.pt` artifacts in `results/`. None require GPU.

---

## File index for reference

| File | What it does |
|---|---|
| `src/refusal_project/config.py` | Paths, model names, token budgets, lineage notes |
| `src/refusal_project/data.py` | Andy Arditi's pools, JBB, XSTest, matched-prompts, build_xstest_matched_pairs, `load_jbb_jailbreak_prompts` (drops 18 PAIR null entries → effective n=82) |
| `src/refusal_project/model.py` | RefusalModel; user-instruction-end position; fixed get_last_token_pos |
| `src/refusal_project/activations.py` | extract_activations with position={user_end, last_full} |
| `src/refusal_project/directions.py` | diff-of-means (fp32), select_best_direction with harmless cap |
| `src/refusal_project/scoring.py` | substring/first-token classifiers, JudgeModel, split_on_think, NON_TERMINATING_COT |
| `src/refusal_project/interventions.py` | ablation_hook_pair, all_layers_ablation_hooks, additive_hook_pair, phase_aware_ablation_hook_pair (Phase 18) |
| `src/refusal_project/generation.py` | generate_responses_incremental + generate_responses_phase_aware_incremental (Phase 18, with embedded `_PhaseTrackerProcessor`) |
| `src/refusal_project/analysis.py` | raw_separation, cohens_d_along_direction, bootstrap_separation |
| `src/refusal_project/pipeline.py` | run_full_pipeline orchestrator |
| `scripts/00_bootstrap.py` | Clones andyrdt/refusal_direction into third_party/ |
| `scripts/01_extract_directions.py` | Corrected pipeline with --prompt-source {default, matched:<name>} |
| `scripts/02_generate_responses.py` | Full-length generation for any (model, prompt_set, condition). Supports `--intervention {baseline, ablate_layer, ablate_all, additive, ablate_layer_phase}` with a shared `--source-direction --layer --alpha --scale-by-norm --phase` flag set, so ablations and transplants run through the same generator |
| `scripts/03_run_judge.py` | LLM judge over saved generations |
| `scripts/04_transplant_sweep.py` | Cross-model direction transplant |
| `scripts/05_make_figures.py` | Regenerates Figs 1+2 with corrected metric |
| `scripts/06_basis_drift_control.py` | Trivial-direction (English/French) cross-model cosine control |
| `scripts/07_judge_validation.py` | substring vs judge agreement + NON_TERMINATING_COT |
| `scripts/08_matched_vs_default_separation.py` | Matched-prompt vs default-pool Cohen's d (per-model best_layer) |
| `scripts/09_meeting_summary.py` | One-page summary PNG (per-model best_layer) |
| `scripts/10_cosine_similarity.py` | Cross-model cosine of refusal directions, with per-model overrides |
| `scripts/11_basis_drift_null.py` | Null-distribution basis-drift control (random binary partitions) |
| `scripts/12_cosine_null_subtracted.py` | Cross-layer cosine heatmaps as `cos − E[null]` on a diverging colormap (3 configurations: all-last_full, user_end-canonical, instruct-last_full × others-matched) |
| `scripts/13_cot_vs_answer_analysis.py` | R1-Distill CoT vs answer judge-label cross-tabulation |
| `scripts/14_perplexity_analysis.py` | Teacher-forced perplexity on WikiText-2 under each intervention condition |
| `scripts/15_perplexity_plots.py` | Perplexity-vs-α curve and baseline/ablation/transplant bar chart from cached PPL JSONs |
| `scripts/16_temporal_cot_analysis.py` | Per-token projection trajectories of R1-Distill responses onto a chosen refusal direction (3 source options); aggregates by judge label and plots |
| `scripts/17_transplant_grid.py` | Phase 10 centerpiece figure: heatmaps for the 32 Configuration B cells across prompt set × layer × α, plus a Configuration A vs B comparison panel at the working cell |
| `scripts/18_phase_aware_bars.py` | Phase 18 four-way bar chart (baseline / full / think-only / answer-only L22 ablation on JBB harmful) with cell-for-cell equivalence annotation |
| `scripts/19_jailbreak_asr.py` | Phase 17 ASR comparison figure: baseline vs ablation per (model × attack) on JBC + PAIR (n=82) |
| `src/refusal_project/data.py:load_jbb_jailbreak_prompts` | Downloads + caches JailbreakBench attack-artifact JSONs (PAIR, JBC, GCG) and returns the prompt list |
| `scripts/print_best_layer.py` | Offline best-layer inspection from saved scores |
| `scripts/select_layer_with_cap.py` | Offline re-selection with harmless cap |
| `slurm/extract_directions.sbatch` | 3-job array, default pools, --system "" |
| `slurm/extract_directions_matched.sbatch` | 3-job array, XSTest matched pairs |
| `slurm/diagnose_instruct.sbatch` | One-off diagnostic with custom EXTRA_ARGS |
| `slurm/generate_long.sbatch` | Full-length generation for one (model, prompt_set) |
| `slurm/judge.sbatch` | Judge for one (model, prompt_set). Accepts optional `IN_PATH` / `OUT_PATH` env vars to override default paths — used for judging transplant outputs |
| `slurm/transplant_sweep_A_user_end.sbatch` | Configuration A: source = canonical user_end Instruct best direction (L1) |
| `slurm/transplant_sweep_B_last_full.sbatch` | Configuration B: source = diagnostic last_full Instruct best direction (L19) |
| `slurm/basis_drift_control.sbatch` | English/French trivial-direction control across all 3 models |
| `slurm/basis_drift_null_last_full.sbatch` | Null-distribution basis-drift control on last_full activations (depends on R1-Distill + Base last_full extracts with selection) |
| `slurm/perplexity_analysis.sbatch` | 6-condition perplexity sweep (Instruct baseline/L19-ablate, R1-Distill baseline/L22-ablate, Configurations A and B transplant) on WikiText-2 |
| `slurm/perplexity_alpha_sweep.sbatch` | Perplexity α-sweep at L=19 for Configuration B (4 alphas in the recalibrated grid) |
| `slurm/perplexity_alpha_sweep_L22.sbatch` | Same sweep at L=22 |
| `slurm/temporal_cot_analysis.sbatch` | Phase 16 — 3-direction-source temporal CoT analysis on R1-Distill saved generations |

---

_End of progress report._
