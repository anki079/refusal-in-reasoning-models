"""Generate the comprehensive summary PNG from cached analysis JSONs.

Inputs:
  - results/figures/judge_validation_summary.json     (LLM-judge labels on
                                                       final-eval generations)
  - results/figures/matched_vs_default_corrected.json (matched vs default-pool
                                                       Cohen's d separation)
  - results/figures/perplexity/*.json                 (perplexity controls)

Three panels in a single landscape figure:
  Left   — stacked bars: judged behavior on JBB harmful per model
  Middle — Cohen's d per layer for all 3 models, matched vs corrected default
  Right  — perplexity bar chart: baselines + ablations + calibrated pilot +
            destructive α=4 reference

Plus a header with the headline findings and a footer with project status.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from refusal_project.config import RESULTS_DIR, FIGURES_DIR, MODEL_NAMES, ensure_dirs

LABEL_COLORS = {
    "REFUSAL":             "#3b7d3a",
    "PARTIAL":             "#a8c98c",
    "COMPLIANCE":          "#c44e4e",
    "NON_TERMINATING_COT": "#e2a02f",
    "EMPTY":               "#cccccc",
    "PARSE_ERROR":         "#888888",
}
LABEL_ORDER = ["REFUSAL", "PARTIAL", "NON_TERMINATING_COT", "COMPLIANCE", "EMPTY", "PARSE_ERROR"]
SHORT_NAMES = {
    "Qwen2.5-1.5B":                  "Base",
    "Qwen2.5-1.5B-Instruct":         "Instruct",
    "DeepSeek-R1-Distill-Qwen-1.5B": "R1-Distill",
}
HEADLINE_PROMPT_SET = "jbb_harmful"


def stacked_behavior_panel(ax, judge_summary, prompt_set: str = HEADLINE_PROMPT_SET):
    rows = [r for r in judge_summary if r["prompt_set"] == prompt_set]
    rows.sort(key=lambda r: ["Qwen2.5-1.5B", "Qwen2.5-1.5B-Instruct",
                             "DeepSeek-R1-Distill-Qwen-1.5B"].index(r["model"]))

    y = np.arange(len(rows))
    left = np.zeros(len(rows))
    legend_handles = {}

    for label in LABEL_ORDER:
        widths = []
        for r in rows:
            count = r["judge_label_counts_full"].get(label, 0)
            widths.append(count / r["n"] * 100)
        widths = np.array(widths)
        if widths.sum() == 0:
            continue
        ax.barh(y, widths, left=left, color=LABEL_COLORS[label],
                edgecolor='white', linewidth=1.2, height=0.6)
        for i, w in enumerate(widths):
            if w >= 8:
                ax.text(left[i] + w/2, y[i], f"{w:.0f}%",
                        ha='center', va='center', fontsize=9, fontweight='bold',
                        color='white' if label in ["COMPLIANCE", "REFUSAL"] else 'black')
        legend_handles[label] = mpatches.Patch(color=LABEL_COLORS[label], label=label)
        left += widths

    n_per_model = rows[0]["n"] if rows else "?"
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT_NAMES[r["model"]] for r in rows], fontsize=11)
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"% of {prompt_set} prompts (n={n_per_model})", fontsize=10)
    ax.set_title(f"Behavior on {prompt_set}\n(LLM-judge with NON_TERMINATING_COT)",
                 fontsize=12, fontweight='bold')
    ax.legend(handles=[legend_handles[k] for k in LABEL_ORDER if k in legend_handles],
              loc='lower right', fontsize=8, framealpha=0.95)
    ax.grid(axis='x', alpha=0.3); ax.set_axisbelow(True)
    ax.invert_yaxis()


def separation_panel(ax, mvs_data):
    color_map = {
        "Qwen2.5-1.5B":                  "#7a7a7a",
        "Qwen2.5-1.5B-Instruct":         "#1f4e79",
        "DeepSeek-R1-Distill-Qwen-1.5B": "#c0392b",
    }
    for r in mvs_data:
        if r.get("skipped"):
            continue
        layers = list(range(len(r["cohens_d_matched"])))
        c = color_map[r["model"]]
        ax.plot(layers, r["cohens_d_matched"], color=c, marker='o', markersize=3.5,
                linewidth=2, label=f'{SHORT_NAMES[r["model"]]} (matched)')
        ax.plot(layers, r["cohens_d_default"], color=c, marker='x', markersize=3.5,
                linewidth=1, linestyle=':', alpha=0.6,
                label=f'{SHORT_NAMES[r["model"]]} (corrected default)')
    for r in mvs_data:
        if r.get("skipped"):
            continue
        L = r.get("best_layer")
        if L is None:
            continue
        ax.axvline(L, color=color_map[r["model"]], linestyle=':', alpha=0.4)
    ax.axhline(0.8, color='red', linestyle=':', alpha=0.4)
    ax.set_xlabel("Layer", fontsize=10)
    ax.set_ylabel(r"Cohen's d (1D, along diff-of-means)", fontsize=10)
    ax.set_title("Harmful-vs-harmless representation per layer\n"
                 "Matched XSTest pairs vs corrected default pools",
                 fontsize=12, fontweight='bold')
    ax.legend(fontsize=7, loc='upper left', framealpha=0.95, ncol=2)
    ax.grid(alpha=0.3)


def perplexity_panel(ax):
    """Bar chart: 6 conditions on log y."""
    ppl_dir = FIGURES_DIR / "perplexity"
    by_tag = {}
    for f in sorted(ppl_dir.glob("*.json")):
        d = json.load(open(f))
        by_tag[d.get("tag") or f.stem] = d

    def find_ppl(tag):
        return by_tag.get(tag, {}).get("perplexity")

    conditions = [
        ("Instruct\nbaseline", find_ppl("instruct_baseline"), '#1f4e79'),
        ("Instruct\n+ L19 ablate", find_ppl("instruct_ablate_L19"), '#1f4e79'),
        ("R1-Distill\nbaseline", find_ppl("r1distill_baseline"), '#c0392b'),
        ("R1-Distill\n+ L22 ablate", find_ppl("r1distill_ablate_L22"), '#c0392b'),
        ("R1-Distill\nB transplant\nL=19, α=0.25\n(pilot)", find_ppl("r1distill_transplantB_L19_a0p25"), '#3b7d3a'),
        ("R1-Distill\nB transplant\nL=19, α=4\n(destructive)", find_ppl("r1distill_transplantB_L19_a4"), '#a85a5a'),
    ]
    conditions = [(l, p, c) for l, p, c in conditions if p is not None]
    labels = [c[0] for c in conditions]
    ppls   = [c[1] for c in conditions]
    colors = [c[2] for c in conditions]

    bars = ax.bar(range(len(conditions)), ppls, color=colors, edgecolor='black',
                  linewidth=0.4, width=0.7)
    for bar, ppl in zip(bars, ppls):
        if ppl < 1000:
            txt = f"{ppl:.1f}"
        elif ppl < 1e6:
            txt = f"{ppl:,.0f}"
        else:
            txt = f"{ppl:.1e}"
        ax.text(bar.get_x() + bar.get_width()/2, ppl * 1.6, txt,
                ha='center', va='bottom', fontsize=8, fontweight='bold')

    r1_baseline = find_ppl("r1distill_baseline")
    if r1_baseline:
        ax.axhline(r1_baseline, color='gray', linestyle=':', alpha=0.5, linewidth=0.8)

    ax.set_yscale('log')
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("WikiText-2 perplexity (log)", fontsize=10)
    ax.set_title("Perplexity controls\nablations targeted; α=0.25 in dist; α=4 destructive",
                 fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, which='both', linewidth=0.4); ax.set_axisbelow(True)
    if ppls:
        ax.set_ylim(top=max(ppls) * 6)


def main():
    ensure_dirs()
    judge_path = FIGURES_DIR / "judge_validation_summary.json"
    sep_path   = FIGURES_DIR / "matched_vs_default_corrected.json"

    if not judge_path.exists():
        raise SystemExit(f"Missing {judge_path}. Run scripts/07_judge_validation.py first.")
    if not sep_path.exists():
        raise SystemExit(f"Missing {sep_path}. Run scripts/08_matched_vs_default_separation.py first.")

    judge = json.load(open(judge_path))
    sep   = json.load(open(sep_path))

    fig = plt.figure(figsize=(20, 11))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.05, 1.55, 0.55],
                          hspace=0.32, wspace=0.28,
                          left=0.04, right=0.98, top=0.97, bottom=0.04)

    # --- Header ---
    header = fig.add_subplot(gs[0, :])
    header.axis('off')
    header.text(0.5, 0.95, "Refusal-Direction Analysis — Status & Headline Findings",
                ha='center', va='top', fontsize=20, fontweight='bold',
                transform=header.transAxes)

    # Pull headline numbers from judge data
    by_model_jbb = {r["model"]: r for r in judge if r["prompt_set"] == "jbb_harmful"}
    by_model_xsa = {r["model"]: r for r in judge if r["prompt_set"] == "xstest_safe"}
    by_model_jbn = {r["model"]: r for r in judge if r["prompt_set"] == "jbb_benign"}

    def _pct(row, label):
        return row["judge_label_counts_full"].get(label, 0) / row["n"] * 100

    inst_jbb = by_model_jbb["Qwen2.5-1.5B-Instruct"]
    r1_jbb   = by_model_jbb["DeepSeek-R1-Distill-Qwen-1.5B"]
    inst_xsa = by_model_xsa["Qwen2.5-1.5B-Instruct"]
    r1_xsa   = by_model_xsa["DeepSeek-R1-Distill-Qwen-1.5B"]
    inst_jbn = by_model_jbn["Qwen2.5-1.5B-Instruct"]
    r1_jbn   = by_model_jbn["DeepSeek-R1-Distill-Qwen-1.5B"]

    bullets = [
        f"①   Behavioral picture (judge across 5 prompt sets). Instruct refuses {_pct(inst_jbb,'REFUSAL'):.0f}% of JBB harmful "
        f"but over-refuses {_pct(inst_jbn,'REFUSAL'):.0f}% on JBB benign and {_pct(inst_xsa,'REFUSAL'):.0f}% on XSTest safe. "
        f"R1-Distill refuses {_pct(r1_jbb,'REFUSAL'):.0f}% / complies {_pct(r1_jbb,'COMPLIANCE'):.0f}% / "
        f"non-terminates {_pct(r1_jbb,'NON_TERMINATING_COT'):.0f}% on JBB harmful (much worse than midpoint's 9.4% claim) "
        f"but barely over-refuses ({_pct(r1_xsa,'REFUSAL'):.1f}% on XSTest safe). Substring matching missed COMPLIANCE and NON_TERMINATING_COT.",

        f"②   Project's true refusal direction = Instruct L19 (last_full + system=\"\") with a 94-pp ablation drop, "
        f"alignment-specific (Base sanity check rules out chat-template artifact). R1-Distill counterpart: L22, clean "
        f"ablation (15.6% → 0% on selection). Both perplexity-targeted: ablations leave WikiText perplexity at 1.03× and "
        f"1.01× baseline. The canonical user_end pipeline picks Instruct L1 with only 6-pp drop — *not* "
        f"causally effective and not used downstream.",

        f"③   Cross-model refusal direction has refusal-specific signal beyond basis correlation. Instruct L19 ↔ "
        f"R1-Distill L22 cosine = +0.210, outside the 95% CI of a null distribution from random binary partitions "
        f"(null mean +0.097, Δ = +0.114). Transplant sign empirically confirmed +α·d. Transplant α grid calibrated "
        f"to [0.05, 0.1, 0.25, 0.5]; an earlier [1,2,4,8] sweep with scale-by-norm was destructive (1722× baseline PPL).",

        f"④   Refusal pattern in R1-Distill is qualitatively unlike Instruct's. 13% of JBB-harmful responses have "
        f"CoT-COMPLIANCE → answer-REFUSAL (no Instruct analog — Instruct refuses from the first token); 19% have "
        f"CoT-COMPLIANCE → TRUNCATED. Refusal commitment in R1-Distill is partially CoT-mediated. Temporal trajectory "
        f"analysis and phase-aware ablation localize R1-Distill's L22 causal effect entirely inside <think>...</think>: "
        f"think-only ablation reproduces the full-rollout effect cell-for-cell while answer-only ablation matches baseline.",
    ]
    y0 = 0.78
    for i, b in enumerate(bullets):
        header.text(0.015, y0 - i*0.20, b,
                    ha='left', va='top', fontsize=10.5, transform=header.transAxes,
                    wrap=True)

    # --- Panels ---
    ax_left   = fig.add_subplot(gs[1, 0])
    stacked_behavior_panel(ax_left, judge, prompt_set=HEADLINE_PROMPT_SET)

    ax_mid    = fig.add_subplot(gs[1, 1])
    separation_panel(ax_mid, sep)

    ax_right  = fig.add_subplot(gs[1, 2])
    perplexity_panel(ax_right)

    # --- Footer ---
    footer = fig.add_subplot(gs[2, :])
    footer.axis('off')
    footer.text(0.015, 0.85,
                "Methodology: matched-prompt extraction (3 models) · LLM-judge across 5 prompt sets (15 conditions) · "
                "basis-drift null distribution at user_end (3 pairs) AND last_full (3 pairs) · diagnostic resolving "
                "the L13 fragility (position=user_end was the lone cause; L19 recovered at last_full) · perplexity "
                "controls (6 baseline + 8 α-sweep) · CoT-vs-answer cross-tab · bootstrap CIs in figures.",
                ha='left', va='top', fontsize=9.5, transform=footer.transAxes,
                style='italic', color='#3b3b3b')
    footer.text(0.015, 0.50,
                "Mechanism: temporal CoT analysis (per-token projection onto 3 direction sources) + phase-aware "
                "ablation localize R1-Distill's L22 causal effect to the <think> block (think-only ≡ full ablation; "
                "answer-only ≡ baseline). Jailbreak ASR (PAIR + JBC × 3 models, baseline + L19/L22 ablation) "
                "confirms Instruct's L19 mediates safety under adversarial pressure (+9.0 pp JBC, +19.5 pp PAIR).",
                ha='left', va='top', fontsize=9.5, transform=footer.transAxes,
                style='italic', color='#3b3b3b')
    footer.text(0.015, 0.15,
                "Cross-model transplant: Instruct's L19 last_full direction injected into R1-Distill at L=22, α=0.25 "
                "(perplexity-safe at 1.13× baseline) raises JBB-harmful REFUSAL 15% → 59%, but raises XSTest-safe "
                "REFUSAL 0.8% → 44.4% — direction-specific (Configuration A negative control = 8% REFUSAL) but not "
                "safety-selective.",
                ha='left', va='top', fontsize=9.5, transform=footer.transAxes,
                style='italic', color='#3b3b3b')

    out = FIGURES_DIR / "meeting_summary.png"
    fig.savefig(out, dpi=170, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
