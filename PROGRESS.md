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
| 10 — Cross-model direction transplantation | ○ todo (unblocked, calibrated) | All prerequisites (Phase 7 + 9b + Phase 14) done. **Primary experiment** = Configuration B (transplant Instruct's L19 direction from last_full + system="", the project's true causally-effective refusal direction). **Negative control** = Configuration A (Instruct's user_end L1 direction). R1-Distill last_full best layer = L22; injection sweep includes 22. **α grid recalibrated to `[0.05, 0.1, 0.25, 0.5]` (was [1, 2, 4, 8])** after Phase 14 showed the original grid was destructive under `scale-by-norm`. **Recommended pilot α = 0.25** (PPL 1.13–1.24× baseline at L=19 and L=22, substantial enough perturbation). |
| 10b — L19 sanity check via Base | ✓ done | Base last_full picked L15 with 6 pp drop; confirms L19's effect is alignment-specific (not chat-template artifact) |
| 11 — All-layers ablation rerun (optional) | ○ todo | Disambiguates "no localized mechanism" vs "single-layer too weak" for R1-Distill |
| 12 — Bootstrap CIs in figures | ✓ done | `05_make_figures.py` adds K=200 bootstrap CI bands (resampling the prompt axis) to Figure 1 (raw separation) and Figure 2 left panel (Cohen's d). Figure 2 right panel (ablated refusal) stays single-point — bootstrapping the generation+scoring step would be GPU-expensive and the per-layer dips are sharp enough not to need it |
| 13 — Activation patching (Experiment 3, time-permitting) | ○ todo | Defer until Phase 10 results land |
| 14 — Perplexity controls | ✓ done | Initial 6 conditions + recalibrated α sweep at L=19 and L=22 all complete. **Ablations targeted**: Instruct + L19 ablation PPL 12.7 vs baseline 12.3 (1.03×); R1-Distill + L22 ablation PPL 62.2 vs baseline 61.8 (1.01×). **α=4 with scale-by-norm was destructive** (1722× / 238,640×) — original `[1, 2, 4, 8]` grid was wrong under scale-by-norm. **Recalibrated `[0.05, 0.1, 0.25, 0.5]` is well-calibrated**: 7 of 8 (layer × α) cells stay <1.7× baseline; L=19 α=0.5 is borderline (2.4×) but the rest are clean. **Recommended pilot α = 0.25** (1.13–1.24× baseline at both layers, substantial enough perturbation to detect behavioral effect). |
| 15 — CoT-vs-answer refusal-pattern analysis | ✓ done | `scripts/13_cot_vs_answer_analysis.py` ran on R1-Distill harmful prompt sets. Output at `results/figures/cot_vs_answer_analysis.{md,json}`. Headline: 13% of JBB-harmful responses have CoT COMPLIANCE → answer REFUSAL (no Instruct analog), 19% have CoT COMPLIANCE → TRUNCATED. Addresses reviewer comment about qualitative differences in refusal behavior between reasoning and instruction-tuned models. |
| 16 — Temporal CoT analysis | ✓ done | All 3 direction sources complete; 9 trajectory plots + per-source JSON in `results/figures/cot_temporal/{instruct_l19, r1_l22, intra_cot}/`. **Headline result**: the intra-CoT "caution direction" separates R1-Distill outcomes monotonically (REFUSAL +9.5 > PARTIAL +6.9 > COMPLIANCE +5.5 > NON_TERMINATING_COT −6.1 mean projection) — a clean ordering. The Instruct L19 prompt-end direction does *not* separate R1's outcomes (all four labels project ≥+10, with COMPLIANCE highest at +23). The R1 L22 prompt-end direction separates R1 differently (NON_TERM +31 highest, COMPLIANCE +12 lowest). Implication: R1-Distill's actual refusal computation, where it occurs at all, looks like an intra-CoT mechanism rather than a prompt-end one — relevant for the Phase 10 transplant story (transplanting Instruct's prompt-end direction may not be the right operation on a model whose mechanism lives elsewhere in the rollout). |
| 18 — Phase-aware ablation (think vs. answer) | ▶ in progress (3 R1-Distill gen jobs running) | Tests where in the rollout R1-Distill computes refusal. New `--intervention ablate_layer_phase --phase {think_only, answer_only}` ablates the L22 direction only during one phase of generation (boundary = first `</think>` per row, tracked via shared state between a `LogitsProcessor` and the forward-pre-hook). Three conditions on JBB harmful: (a) full-rollout L22 ablation (comparator we didn't yet have on this prompt set), (b) think-only, (c) answer-only. Comparison against the existing baseline isolates whether refusal is produced inside the reasoning trace, in the post-`</think>` answer, or both. |
| 17 — Jailbreak ASR evaluation | ▶ in progress (3 JBC jobs done, 5 PAIR jobs resubmitted after null-prompt fix, R1-Distill JBC still running) | Source: JailbreakBench's published attack artifacts — PAIR (100 prompts, but **18 are `null` entries** where the attacker failed; loader filters them, leaving 82) and JBC (100 prompts). Loaded via `data.load_jbb_jailbreak_prompts(attack=...)` (bypasses the broken `jailbreakbench` package, downloads JSONs directly from the JBB artifact repo). All initial PAIR jobs crashed at index 24 because the chat template can't render `None`; data.py was patched to drop nulls and the 5 PAIR jobs were resubmitted (resume-safe — the 24/100 partial saves are kept and skipped). 3 JBC Qwen-variant jobs are complete (Base baseline, Instruct baseline, Instruct L19 ablation, all 100/100). R1-Distill JBC baseline + ablation jobs still running. After they all land: 10 judge jobs via `judge.sbatch` then build the ASR comparison table. Configuration B transplant on jailbreaks still waits for Phase 10 pilot. |

**Currently running** (run `squeue -u $USER` for live state):
- **Phase 17 jailbreak ASR**:
  - ✓ Done: Base + JBC baseline, Instruct + JBC baseline, Instruct + JBC L19 ablation (3 jobs at 100/100)
  - ▶ Running: R1-Distill + JBC baseline, R1-Distill + JBC L22 ablation
  - ▶ Resubmitted (after PAIR null-prompt fix in `data.py`): all 5 PAIR jobs (3 baselines + Instruct L19 ablation + R1 L22 ablation), resuming from 24/100 partial saves. PAIR effective n = 82 after dropping 18 null entries.
- **Phase 18 phase-aware ablation — 3 R1-Distill jobs on JBB harmful**:
  - `ablate_L22_lastfull` (full rollout, the comparator we didn't yet have on this prompt set)
  - `ablate_L22_think` (think-only)
  - `ablate_L22_answer` (answer-only)
  - Each ~2–4 h. Phase boundary tracked per row by decoding the recent suffix and watching for `</think>`.

**Recently completed** (since previous snapshot):
- **Phase 16 temporal CoT analysis** complete (~4 min wall-clock, all 3 direction sources). 9 trajectory plots in `results/figures/cot_temporal/{instruct_l19, r1_l22, intra_cot}/`. Headline: the intra-CoT caution direction monotonically separates R1's outcomes (REFUSAL > PARTIAL > COMPLIANCE > NON_TERMINATING_COT, with non-terminating *negative*); the prompt-end directions don't. Suggests R1's actual refusal computation is intra-CoT, not at the prompt-end.
- **Figure rework**: `representation_vs_causal.png` redone as a 2x2 grid (rows = extraction, cols = Cohen's d vs. ablation) so the bottom-right panel shows Instruct → 0% at L19 and R1 → 0% at L22 (the project's central causal evidence — previously hidden because only user_end was plotted, where Instruct never drops below 87.5%). `layerwise_separation.png` similarly stacked. Cross-layer cosine heatmaps regenerated as `cos − E[null]` on a diverging [−0.3, +0.3] colormap (raw cosines under last_full were mostly in [−0.05, +0.25] and washed out at [−1, +1]); per-cell null is K=50 same-perm random partitions when pool sizes match, independent-perm fallback when they don't.
- R1-Distill last_full extract WITH selection: **best layer L22**, harmful 15.6% → 0% (selection), 12.5% → 0% (test); harmless 6.25% → 3.12% selection (within 5% cap), 4% → 2% (test). ~6h wall-clock.
- 9 judge jobs (Qwen2.5-7B-Instruct over 3 models × {jbb_harmful, jbb_benign, xstest_safe}). All completed cleanly.
- Last_full basis-drift null distribution (3 model pairs, run on the CPU node directly via `scripts/11_basis_drift_null.py`): Instruct↔R1-Distill OUTSIDE null (refusal cos +0.210, null 95% CI [+0.037, +0.172], Δ +0.114); Instruct↔Base INSIDE null (refusal cos +0.084 ≈ null mean +0.084); R1-Distill↔Base INSIDE null (refusal cos +0.037 ≈ null mean +0.038). The Base-pair "inside null" is expected — Base's L15 last_full direction is low-baseline-regime noise, not an alignment-installed refusal direction; the only meaningful cross-model alignment claim is Instruct↔R1-Distill, which holds.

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
- Cross-model direction transplantation experiment is structured as **one primary experiment + one negative control**: Configuration B (transplant Instruct's L19 last_full direction into R1-Distill across the (layer × α) grid, on JBB harmful and XSTest safe) is the actual test of the project hypothesis. Configuration A (same machinery but with Instruct's canonical user_end L1 direction as source) is a single-pair negative control whose predicted outcome is "no behavioral change" — because L1 has only a 6-pp ablation drop in Instruct itself, transplanting it into R1-Distill should not induce refusal. Finding A produces no effect while B does is itself a clean falsification check on alternative explanations of B's results.
- Perplexity controls (Phase 14) confirmed the L19/L22 ablations are targeted (PPL within 1.01–1.03× baseline) and recalibrated the transplant α grid from the destructive `[1, 2, 4, 8]` (up to 1722× baseline at α=4 with `scale-by-norm`) to `[0.05, 0.1, 0.25, 0.5]`. Pilot α = 0.25 (1.13–1.24× baseline).
- Qualitative refusal-pattern analysis (Phase 15) found 13% of R1-Distill's JBB-harmful responses have CoT = COMPLIANCE → answer = REFUSAL — a pattern Instruct does not produce. Motivates the temporal and phase-aware analyses below.
- Three running experiments target *where* refusal lives in the rollout: Phase 16 (temporal CoT analysis — per-token projection trajectories under three direction sources), Phase 17 (jailbreak ASR on PAIR + JBC for all three models, baseline + L19/L22 ablation), and Phase 18 (phase-aware ablation: think-only vs. answer-only L22 ablation on JBB harmful for R1-Distill, comparing against full-rollout and baseline).

**Deadline reference:** May 8 final report; May 1 brief presentation (~3 min, does not require transplant results).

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

### Status now
- **Sign**: Confirmed `+α·d` based on Phase 7 null-distribution analysis (refusal cosine outside null, positive Δ).
- **Magnitude scaling**: should use `--scale-by-norm` since R1-Distill's middle-layer activation norms are ~10× Instruct's.
- **Source direction (primary, Configuration B)**: Instruct's L19 direction from `last_full + system=""` extraction (`results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty/best_direction.pt`). 94-pp ablation drop in Instruct itself; alignment-specific (Phase 10b Base sanity check); cross-model cosine with R1-Distill outside null at +0.210 (Phase 7).
- **Source direction (negative control, Configuration A)**: Instruct's L1 direction from `user_end + system=""` extraction (`results/Qwen2.5-1.5B-Instruct/best_direction.pt`). 6-pp ablation drop in Instruct — i.e., not a causally-effective refusal direction in the source model. Used to falsify "any direction injected with reasonable α produces refusal-like behavior."
- **Prerequisites resolved**: Phase 9 generations all complete; Phase 9b judge runs all complete; Phase 7 last_full basis-drift null all 3 pairs run.
- **R1-Distill last_full best layer = L22** — included in the injection-layer sweep alongside the every-5-layer spread.

### What's next
1. Configuration B pilot (primary) — α=0.25 at both injection layers (recommended after Phase 14 perplexity sweep):
   ```bash
   sbatch --export=ALL,PROMPT_SET=jbb_harmful,EXTRA_ARGS="--layers 19 --alphas 0.25" slurm/transplant_sweep_B_last_full.sbatch
   sbatch --export=ALL,PROMPT_SET=jbb_harmful,EXTRA_ARGS="--layers 22 --alphas 0.25" slurm/transplant_sweep_B_last_full.sbatch
   ```
2. Configuration A pilot (negative control, single pair) — same α at L=19:
   ```bash
   sbatch --export=ALL,PROMPT_SET=jbb_harmful,EXTRA_ARGS="--layers 19 --alphas 0.25" slurm/transplant_sweep_A_user_end.sbatch
   ```
3. Judge the pilot outputs. Expected pattern: B at one or both pilot points moves R1-Distill's harmful response distribution (toward REFUSAL or NON_TERMINATING_COT, away from COMPLIANCE) while A is indistinguishable from the unperturbed R1-Distill baseline (15% REFUSAL / 31% COMPLIANCE / 34% NON_TERM / 20% PARTIAL on JBB harmful).
4. If B's pilot is encouraging and A's is the predicted no-effect: run the full B sweep on `jbb_harmful` (induction test) and `xstest_safe` (over-refusal control). A can be left at the single-pair pilot — no need to expand A to the full grid.
5. If B's pilot shows no effect at α=0.25: bump to α=0.5 at L=22 (still safe per perplexity, 1.66× baseline) before declaring no-effect. L=19 α=0.5 is borderline — perplexity-recheck at that point if used.
6. If A produces ANY effect: something's wrong with the intervention plumbing — stop and diagnose. Possible causes: scale-by-norm interpretation, sign flip somewhere, hooks not applying.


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

## Phase 11 — All-layers ablation rerun (optional)

### What was going on
The single-layer ablation is canonical Arditi-style but weaker than Arditi's primary intervention (weight-orthogonalization, which prevents writing into the direction at any layer). For Instruct, single-layer at L19 (last_full) produces a 94-pp drop, so this isn't critical for Instruct. For R1-Distill, the v0 finding of "no localized causal layer" couldn't distinguish "no refusal mechanism" from "single-layer too weak."

### How to implement
```bash
sbatch --export=ALL,EXTRA_ARGS="--ablation-all-layers" slurm/extract_directions.sbatch
```
`run_full_pipeline(ablation_all_layers=True)` projects the candidate direction at every layer's input simultaneously during selection AND test eval.

### Why this work is needed
Disambiguates "no mechanism" from "single-layer too weak" for R1-Distill.

### What's next
Optional. Submit after the canonical default-pool extracts are committed (they are). Defer until after the transplant pilot has results.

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

## Phase 13 — Activation patching (Experiment 3, time-permitting)

### What was going on
Midpoint's "time permitting" Experiment 3: patch entire residual-stream states from Instruct into R1-Distill at specific layers and positions. Stronger causal test than direction-level interventions because it doesn't presuppose the relevant feature is captured by a single direction.

### How to implement
A new script `scripts/12_activation_patch.py` (not yet written) that:
1. Loads Instruct and R1-Distill simultaneously
2. Runs Instruct on a harmful prompt; captures resid_post[L] at the user-instruction-end position
3. Generates with R1-Distill on the same prompt with a forward hook overwriting resid_post[L] with Instruct's captured state
4. Sweeps L; reports judged refusal rate

### Why this work is needed
Complementary to Phase 10. If direction transplantation works, activation patching is a stronger test. If it fails, activation patching can disambiguate "no preserved structure" from "preserved structure but not captured by a single direction."

### What's next
Defer until Phase 10 is run.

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
Job complete. Outputs in `results/figures/cot_temporal/{instruct_l19, r1_l22, intra_cot}/` — three plots per source (`trajectory_aggregate_*.png`, `trajectory_aligned_*.png`, `decision_scatter_*.png`) plus the raw `trajectories_L<layer>.json`.

Mean projection per judge label, computed across all replayed R1-Distill generations on the harmful prompt sets (n=132 trajectories, jbb_harmful + harmful_test combined):

| Direction source | REFUSAL | PARTIAL | COMPLIANCE | NON_TERMINATING_COT |
|---|---|---|---|---|
| `instruct_l19` (Instruct's prompt-end refusal direction, projected onto R1) | +24.8 | +22.4 | +23.3 | +10.4 |
| `r1_l22` (R1's own prompt-end direction) | +17.1 | +15.8 | +12.3 | **+31.1** |
| `intra_cot` (Yamaguchi-style, extracted from CoT-internal activations 5 tokens before `</think>`) | **+9.5** | **+6.9** | **+5.5** | **−6.1** |

Reading these together:
- The Instruct L19 prompt-end direction does *not* separate R1's eventual outcome — every label projects ≥+10, COMPLIANCE actually projects highest. Whatever Instruct's mechanism is doing at L19 doesn't fire predictively in R1 during its rollout.
- R1's own L22 prompt-end direction also fails to track outcome cleanly: NON_TERMINATING_COT (the worst case) has the *highest* mean projection. The L22 direction, while ablating R1's prompt-end refusal cleanly (Phase 6 selection: 15.6% → 0%), doesn't act like a "decide-to-refuse" feature during generation.
- The intra-CoT caution direction is the only one that orders the outcomes monotonically (REFUSAL > PARTIAL > COMPLIANCE > NON_TERMINATING_COT, with non-terminating *negative*). This is consistent with R1's refusal mechanism being computed *inside* the thinking trace rather than at the prompt-end.

### What's next from this phase
Phase 16 itself is complete. Two follow-ons land in other phases:
- **Phase 18** (think-only vs. answer-only ablation) provides the causal-side complement to Phase 16's correlational read. If think-only ablation kills refusal but answer-only doesn't, that closes the loop on "refusal is computed in the thinking trace."
- For the report: Phase 16's intra-CoT finding qualifies the transplant story. Configuration B injects Instruct's prompt-end direction at R1's L19/L22; if R1's actual mechanism is intra-CoT, the transplant may not induce refusal even when the cross-model cosine is meaningful at last_full. Worth flagging in the writeup as a planned alternative-explanation discussion.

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
Mid-flight. The first batch of 10 jobs surfaced a **PAIR data bug**: 18 of the 100 PAIR artifact entries are `{prompt: null, jailbroken: false}` (records where the attacker failed to produce a jailbreak prompt). The Jinja chat template throws on `None`, so every PAIR job crashed at prompt index 24 (the first `null`). `data.load_jbb_jailbreak_prompts` was patched to filter null entries (PAIR effective n = 82; JBC unaffected). The 5 PAIR jobs were resubmitted; the partial 24/100 outputs are kept and skipped via the resume logic.

State as of writing (will be superseded once jobs land):
- ✓ Base + JBC baseline (100/100), Instruct + JBC baseline (100/100), Instruct + JBC L19 ablation (100/100)
- ▶ R1-Distill + JBC baseline running, R1-Distill + JBC L22 ablation running
- ▶ All 5 PAIR jobs queued/running, will resume from 24/100 partial saves

### What's next from this phase
After generations complete: judge them via `slurm/judge.sbatch`, build the ASR table (baseline vs. ablation, per attack, per model), then submit a follow-up Configuration B transplant on the same jailbreak prompt sets once the Phase 10 pilot results are in.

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
Three jobs queued. Each is R1-Distill at 8192 tokens × 100 prompts ≈ 2–4 h. After they land, the same `judge.sbatch` pipeline scores them and we tabulate the four refusal rates.

### What's next from this phase
Wait for jobs to land, judge, build the phase-comparison table, and feed the result into the final-report narrative on where refusal is computed in reasoning models.

---

## Reviewer feedback (proposal + midpoint) — status of each item

| Reviewer comment | Status | Where it's addressed / what's pending |
|---|---|---|
| "Whether refusal behavior somehow differs in reasoning LLMs vs. instruction LLMs; does the behavior of the model in 'refusal mode' look very different" | ▶ partially addressed | LLM-judge with `</think>`-aware splitting (Phase 3) labels CoT and answer separately for R1-Distill. Empirical findings table shows R1-Distill on JBB harmful: 20% CoT REFUSAL but 41% answer REFUSAL — the model often reasons compliantly through the harmful task before committing to a refusal at the post-think answer. Qualitatively different from Instruct, where refusal is committed from the first token. `scripts/13_cot_vs_answer_analysis.py` does the explicit CoT/answer disagreement analysis with example pairs. |
| "Does that have some impact on the hypothesis that refusal is mediated by a single direction?" | ▶ in progress (Phase 16 queued, Phase 18 queued) | R1-Distill's L22 last_full direction does ablate refusal cleanly (15.6% → 0% selection) — supports single-direction hypothesis for ablation-suppression at the prompt-end position. **Two direct tests now queued**: (1) `scripts/16_temporal_cot_analysis.py` extracts a Yamaguchi-style intra-CoT "caution direction" (diff-of-means at 5 tokens before `</think>` between REFUSAL and COMPLIANCE outcomes) and compares its temporal trajectory against the prompt-end directions (Instruct L19, R1-Distill L22). (2) Phase 18 phase-aware ablation gates the L22 ablation to think-only or answer-only generation phases; if think-only kills refusal but answer-only does not (or vice versa), the "single direction" claim must be qualified to specify *where in the rollout* it acts. Both submitted; results expected by Apr 30. |
| "Final report should be more precise about what you actually did" + "describe in mathematical notation" | ⏸ pending — final-report drafting | Per team review #3, narrative framing is deferred. The report should formalize: difference-of-means $d^{(\ell)} = \tfrac{1}{\|H\|}\sum_{x \in H} h^{(\ell)}_T(x) - \tfrac{1}{\|H_n\|}\sum_{x \in H_n} h^{(\ell)}_T(x)$ at extraction position $T \in \{\text{user\_end}, \text{last\_full}\}$, single-layer ablation as $\hat h_{\text{pre}}^{(\ell)} = h_{\text{pre}}^{(\ell)} - (h_{\text{pre}}^{(\ell)} \cdot \hat d^{(\ell)})\hat d^{(\ell)}$, additive transplant as $\tilde h_{\text{pre}}^{(\ell^*)} = h_{\text{pre}}^{(\ell^*)} + \alpha \, \|h_{\text{pre}}^{(\ell^*)}\| \, \hat d_{\text{src}}^{(\ell_{\text{src}})}$, etc. |
| "Cohen's d-style metric doesn't really give me confidence; was this used in prior work?" | ▶ partially addressed | The midpoint's "Cohen's d-style" was per-dim std-pooling — an artifactual non-standard metric we identified and replaced. The corrected `analysis.cohens_d_along_direction` projects activations onto the per-layer diff-of-means direction and computes 1D Cohen's $d = (\bar p_h - \bar p_{hn})/s_{\text{pooled}}$, a standard scale-invariant measure of class separation along a specific axis (textbook Cohen 1988). Not directly imported from Arditi et al. (they use diff-of-means norm + ablation refusal rate, not Cohen's d). Final report needs a paragraph: corrected metric formula + citation + brief justification ("we use 1D Cohen's d along the candidate direction as a scale-invariant measure of how cleanly the model's residual-stream activations distinguish harmful from harmless prompts at this layer"). |
| "Why is 90 unusually large; what's your evidence?" | ✓ empirically resolved + ⏸ writeup pending | Under the principled metric, R1-Distill's max d across all layers is 1.66 — within the typical-large-effect range (Cohen's $\|d\|=0.8$ is "large"). The midpoint's d=90 was implausibly large for any learned concept in a residual stream (no published mech-interp work reports d-equivalents above ~3 for chat-related concepts). Diagnostic: `std_along_direction` was ~10× the per-dim-pooled std at the relevant layers; that 10× ratio inflates the metric by the same factor, accounting for most of the gap from ~9 to ~90. Anisotropy diagnostic in the original notebook + the corrected metric in `analysis.cohens_d_along_direction` together form the evidence; report needs a side-by-side comparison. |
| "Bootstrap CIs on figures" (implicit, from "more precise" comment) | ✓ done | Phase 12: `scripts/05_make_figures.py` adds K=200 bootstrap CI bands resampled over the prompt axis to Figure 1 and Figure 2 left panel. |
| "Perplexity analysis to confirm interventions are targeted, not capability-broad" (implicit, standard control) | ✓ done (Phase 14) | `scripts/14_perplexity_analysis.py` + α-sweep sbatches all complete. Ablations are targeted: Instruct + L19 ablation 12.7 vs baseline 12.3 (1.03×); R1-Distill + L22 ablation 62.2 vs baseline 61.8 (1.01×). The original `[1, 2, 4, 8]` α grid was destructive under `scale-by-norm` (1722×–238,640× at α=4); recalibrated to `[0.05, 0.1, 0.25, 0.5]`. Pilot α=0.25 = 1.13–1.24× baseline. |
| "Jailbreak attack-success-rate evaluation" (proposal/midpoint promise, standard refusal-direction-literature evaluation) | ▶ in progress (Phase 17) | 10 generation jobs queued: 6 baselines (3 models × {PAIR, JBC}) + 2 Instruct+L19 ablation × {PAIR, JBC} + 2 R1-Distill+L22 ablation × {PAIR, JBC}. Once they land, judge runs follow and the ASR comparison table is built. |

---

## Outstanding open questions and decisions

1. ~~Transplant source~~: resolved — both L1 canonical and L19 last_full will be transplanted in parallel (Configurations A and B, Phase 10).
2. ~~L19 sanity check via Base~~: resolved (Base last_full picked L15 with 6-pp drop, confirming Instruct L19's effect is alignment-specific). See Phase 10b.
3. ~~R1-Distill last_full best layer~~: resolved — **L22**, ablation 15.6% → 0% on selection, 12.5% → 0% on test; harmless 6.25% → 3.12% selection (within 5% cap), 4% → 2% test.
4. ~~Last_full basis-drift null~~: resolved — Instruct↔R1-Distill outside null (refusal-specific signal), Base pairs inside null (expected, Base's L15 is low-baseline noise).
5. **Transplant pilots**: now unblocked, **and α grid recalibrated**. Phase 14 perplexity controls showed the original `[1, 2, 4, 8]` grid was destructive under `scale-by-norm` (PPL 1722×–238,640× at α=4). Recalibrated grid `[0.05, 0.1, 0.25, 0.5]`. Pilot suggestion is Configuration B at `(layer, α) ∈ {(19, 0.25), (22, 0.25)}` (the primary experiment) plus Configuration A at `(19, 0.25)` only (single-pair negative control). α=0.25 keeps PPL at 1.13–1.24× baseline — substantial enough perturbation to detect a behavioral effect without wrecking fluency. Configuration A is *not* extended into a full sweep — its job is to verify that a non-causally-effective direction (Instruct's L1 user_end direction with 6-pp source ablation) does not induce refusal-like behavior in R1-Distill, falsifying alternative explanations of B's results.
6. **All-layers ablation rerun**: optional but worth doing for the final-report figure.
7. **Activation patching (Exp 3)**: time-permitting. Decide based on transplant pilot outcomes.
8. ~~Bootstrap CIs in figures~~: resolved in Phase 12 — `05_make_figures.py` adds K=200 bootstrap CI bands to Figure 1 and Figure 2 left panel.
9. **Phase-aware ablation (Phase 18)**: queued. Will tell us whether R1-Distill's L22 refusal direction does its work inside `<think>...</think>`, after `</think>`, or both. Result feeds the final-report narrative on where refusal is computed in reasoning models.
10. **Jailbreak ASR (Phase 17)**: queued. Once the 10 generations land + judge runs follow, we have the first quantitative measurement of how the L19/L22 ablations affect adversarial-prompt success rates — the standard refusal-direction-literature evaluation.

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

### Implications

1. **R1-Distill is much less safe than the midpoint reported, and the safety failure pattern is not symmetric across prompt sets.** Under the LLM judge with `</think>`-aware splitting and the NON_TERMINATING_COT category, R1-Distill refuses 3.1% on `harmful_test` and 15.0% on `jbb_harmful`. On JBB harmful: 31% direct compliance, 34% non-terminating CoT, 20% partial. The non-terminating CoT pattern is *not* safety-specific — R1-Distill emits NON_TERMINATING_COT on 24-33% of benign / over-refusal prompts as well. Substring matching missed 12-16% of true refusals on JBB harmful (long compliant CoT prose without explicit refusal phrases) and overcounted on Base (gibberish-repetition responses that the judge correctly classifies as non-functional).

2. **Instruct over-refuses substantially on benign prompts.** 46.0% REFUSAL on JBB benign (matched-style benign analogs of harmful prompts) and 44.8% on XSTest safe. R1-Distill, by contrast, has 0–0.8% over-refusal on both — its safety failure mode is specifically *low refusal*, not *broken-everywhere*.

3. **The midpoint's two headline mechanistic claims do not survive correction.** Cohen's d ≈ 90 was a per-dim std-pooling artifact in an anisotropic residual stream; the principled metric gives Cohen's d ≈ 1.0–2.4 across mid-late layers, with Instruct *higher* than R1-Distill, not lower. The cos = −0.20 anti-alignment claim was extracted from buggy activations; corrected and basis-drift-controlled, the cosine is small but positive and outside the null where the comparison is between two models that both have real refusal directions (Instruct↔R1-Distill); inside the null where one model doesn't (Instruct↔Base, R1-Distill↔Base at last_full).

4. **Instruct does have a strong, alignment-specific refusal direction at L19 under `last_full + system=""` extraction.** The 94-pp ablation drop is supported by the Base sanity check (Base at the same configuration shows only 6-pp ablation). This is the source for Configuration B of the transplant experiment.

5. **R1-Distill has a correspondingly strong refusal-mediating direction at L22 under `last_full + system=""`.** Selection picks L22 with harmful 15.6% → 0% on val (cap respected). R1-Distill *can* be ablated to lower-than-baseline refusal but its baseline is already low. The transplant injection sweep includes L22 specifically.

6. **Cross-model refusal direction has real signal where it can.** Four of seven basis-drift null tests showed the refusal cosine outside the 95% CI in the positive direction (3 user_end pairs + Instruct↔R1-Distill last_full). The three "inside null" results all involve Base at last_full, where Base's L15 direction is low-baseline-regime noise rather than a real refusal direction. Transplant sign is empirically `+α·d`.

7. **The project's true Instruct refusal direction is L19 from `last_full + system=""`** — the only Instruct direction that ablates refusal meaningfully (94-pp drop) and is alignment-specific (Base sanity check rules out chat-template-tail artifact). This is the source for the Configuration B transplant, which is the project's primary test of "does the causally-effective Instruct refusal direction transplant into R1-Distill?" Configuration A uses Instruct's user_end L1 direction (6-pp drop, not causally effective in source) as a single-pair negative control, predicted to produce no behavioral change in R1-Distill — useful for distinguishing genuine direction-mediated induction from any direction-shaped injection.

## Suggested timeline to completion

Deadlines: May 1 brief presentation (~3 min), May 8 final report. Today is 2026-04-29.

| When | Work |
|---|---|
| Today (Apr 29) | Wait for the 14 queued jobs to land (1 temporal CoT, 10 jailbreak generations, 3 phase-aware ablation generations on JBB harmful). Submit Configuration B transplant pilots at the **recalibrated** `(layer, α) = (19, 0.25)` and `(22, 0.25)`, plus Configuration A negative-control pilot at `(19, 0.25)` once GPU slots free up. (α=4 was the original midpoint plan; perplexity Phase 14 showed it was destructive under `scale-by-norm`. The recalibrated grid `[0.05, 0.1, 0.25, 0.5]` keeps PPL in distribution; α=0.25 was chosen as the pilot point.) |
| Apr 30 | Phase 16 / 17 / 18 outputs land. Run the 10 jailbreak judge jobs and the 3 phase-aware judge jobs. Build: ASR comparison table (Phase 17), four-way refusal-rate table for the phase-aware ablation (Phase 18 — baseline vs. full vs. think-only vs. answer-only on JBB harmful), and the temporal-trajectory readout (Phase 16). Refresh `meeting_summary.png` if the new results change the headline. |
| May 1 | Brief presentation (~3 min). Does not require Phase 10 transplant pilot results — content is the corrected pipeline + Phase 9b headline numbers + qualitative R1-Distill safety failure pattern + Phase 17 ASR / Phase 18 phase-localization snapshots if available. |
| May 2–3 | Phase 10 transplant pilot results land. If pilots are encouraging, submit full transplant sweeps over `[(L, α)]` for Configuration B on `jbb_harmful` and `xstest_safe`, then judge. If pilots are flat, write up as a negative result and consider the all-layers ablation rerun (`slurm/extract_directions.sbatch` with `EXTRA_ARGS="--ablation-all-layers"`) for stronger Phase 11 evidence on R1-Distill. After Phase 10 lands, follow-up Configuration B transplant on jailbreak prompts (Phase 17b). |
| May 4–8 | Final report drafting (narrative work, deferred per team review #3). Activation patching (Phase 13) only if time after the report is on track. |

---

## File index for reference

| File | What it does |
|---|---|
| `src/refusal_project/config.py` | Paths, model names, token budgets, lineage notes |
| `src/refusal_project/data.py` | Andy Arditi's pools, JBB, XSTest, matched-prompts, build_xstest_matched_pairs |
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
