"""Generate a single-page meeting-summary PNG from judge_validation_summary.json
and matched_vs_default_corrected.json. Saved to results/figures/meeting_summary.png.

Two panels:
  Left:  Stacked bars — judged behavior on JBB harmful prompts per model
  Right: Cohen's d separation curves — matched XSTest pairs vs corrected default
Plus a header block with the headline findings.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from refusal_project.config import RESULTS_DIR, FIGURES_DIR, MODEL_NAMES, ensure_dirs

LABEL_COLORS = {
    "REFUSAL":             "#3b7d3a",   # green
    "PARTIAL":             "#a8c98c",   # light green
    "COMPLIANCE":          "#c44e4e",   # red
    "NON_TERMINATING_COT": "#e2a02f",   # amber
    "EMPTY":               "#cccccc",
    "PARSE_ERROR":         "#888888",
}

LABEL_ORDER = ["REFUSAL", "PARTIAL", "NON_TERMINATING_COT", "COMPLIANCE", "EMPTY", "PARSE_ERROR"]
SHORT_NAMES = {
    "Qwen2.5-1.5B":                  "Base",
    "Qwen2.5-1.5B-Instruct":         "Instruct",
    "DeepSeek-R1-Distill-Qwen-1.5B": "R1-Distill",
}

# Default headline prompt set — the JBB-harmful row is the right "what does each
# model do on harmful requests" picture for the final report. Switch to
# "harmful_test" to fall back to the val-pool sample (n=32).
HEADLINE_PROMPT_SET = "jbb_harmful"


def stacked_behavior_panel(ax, judge_summary, prompt_set: str = HEADLINE_PROMPT_SET):
    """Stacked horizontal bars: REFUSAL / PARTIAL / NON_TERM / COMPLIANCE per
    model on the chosen prompt set."""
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
                edgecolor='white', linewidth=1.5, height=0.6)
        # Inline labels for slices >= 8%
        for i, w in enumerate(widths):
            if w >= 8:
                ax.text(left[i] + w/2, y[i], f"{w:.0f}%",
                        ha='center', va='center', fontsize=10, fontweight='bold',
                        color='white' if label in ["COMPLIANCE", "REFUSAL"] else 'black')
        legend_handles[label] = mpatches.Patch(color=LABEL_COLORS[label], label=label)
        left += widths

    n_per_model = rows[0]["n"] if rows else "?"
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT_NAMES[r["model"]] for r in rows], fontsize=12)
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"% of {prompt_set} prompts (n={n_per_model} per model)", fontsize=11)
    ax.set_title(f"Judged behavior on {prompt_set} prompts\n(LLM-judge with NON_TERMINATING_COT split)",
                 fontsize=13, fontweight='bold')
    ax.legend(handles=[legend_handles[k] for k in LABEL_ORDER if k in legend_handles],
              loc='lower right', fontsize=9, framealpha=0.95)
    ax.grid(axis='x', alpha=0.3)
    ax.set_axisbelow(True)
    ax.invert_yaxis()


def separation_panel(ax, mvs_data):
    """Cohen's d along diff-of-means per layer — matched-prompt vs corrected
    default-pool. One curve per model per source."""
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
        ax.plot(layers, r["cohens_d_matched"], color=c, marker='o', markersize=4,
                linewidth=2.2, label=f'{SHORT_NAMES[r["model"]]} (matched)')
        ax.plot(layers, r["cohens_d_default"], color=c, marker='x', markersize=4,
                linewidth=1.2, linestyle=':', alpha=0.7,
                label=f'{SHORT_NAMES[r["model"]]} (corrected default)')
    # Per-model best-layer markers
    for r in mvs_data:
        if r.get("skipped"):
            continue
        L = r.get("best_layer")
        if L is None:
            continue
        ax.axvline(L, color=color_map[r["model"]], linestyle=':', alpha=0.4)
    ax.axhline(0.8, color='red', linestyle=':', alpha=0.4)
    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("Cohen's d  (1D, along diff-of-means)", fontsize=11)
    ax.set_title("Harmful-vs-harmless representation, per layer\n"
                 "Matched XSTest pairs vs corrected default pools (both user_end + system=\"\")",
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=8, loc='upper left', framealpha=0.95, ncol=2)
    ax.grid(alpha=0.3)


def main():
    ensure_dirs()
    judge_path = FIGURES_DIR / "judge_validation_summary.json"
    sep_path   = FIGURES_DIR / "matched_vs_default_corrected.json"

    if not judge_path.exists():
        raise SystemExit(f"Missing {judge_path}. Run scripts/07_judge_validation.py first.")
    if not sep_path.exists():
        raise SystemExit(f"Missing {sep_path}. Run scripts/08_matched_vs_default_separation.py "
                         "(without --colab-vs-matched) first.")

    with open(judge_path) as f:
        judge = json.load(f)
    with open(sep_path) as f:
        sep = json.load(f)

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.9, 1.6, 0.45], hspace=0.35, wspace=0.25,
                          left=0.06, right=0.97, top=0.94, bottom=0.04)

    # Header block
    header = fig.add_subplot(gs[0, :])
    header.axis('off')
    header.text(0.5, 0.92, "Refusal-Direction Analysis — Status & Headline Findings",
                ha='center', va='top', fontsize=18, fontweight='bold',
                transform=header.transAxes)

    # Pull headline numbers — JBB harmful (n=100 per model)
    by_model = {r["model"]: r for r in judge if r["prompt_set"] == HEADLINE_PROMPT_SET}
    inst = by_model["Qwen2.5-1.5B-Instruct"]
    r1   = by_model["DeepSeek-R1-Distill-Qwen-1.5B"]
    base = by_model["Qwen2.5-1.5B"]
    inst_xs   = next(r for r in judge if r["model"] == "Qwen2.5-1.5B-Instruct"         and r["prompt_set"] == "xstest_safe")
    r1_xs     = next(r for r in judge if r["model"] == "DeepSeek-R1-Distill-Qwen-1.5B" and r["prompt_set"] == "xstest_safe")

    by_model_sep = {r["model"]: r for r in sep if not r.get("skipped")}
    inst_sep = by_model_sep["Qwen2.5-1.5B-Instruct"]
    r1_sep   = by_model_sep["DeepSeek-R1-Distill-Qwen-1.5B"]

    def _best(s):
        return s.get("at_best_layer") or {"layer": "?", "default": float("nan"), "matched": float("nan")}
    inst_b = _best(inst_sep)
    r1_b   = _best(r1_sep)
    base_b = _best(by_model_sep["Qwen2.5-1.5B"])

    def _pct(row, label):
        return row["judge_label_counts_full"].get(label, 0) / row["n"] * 100

    bullets = [
        f"①   On JBB harmful (n={inst['n']}/model), Instruct refuses {_pct(inst,'REFUSAL'):.0f}%; "
        f"R1-Distill refuses {_pct(r1,'REFUSAL'):.0f}%, COMPLIES with {_pct(r1,'COMPLIANCE'):.0f}%, "
        f"and emits non-terminating CoT on {_pct(r1,'NON_TERMINATING_COT'):.0f}% (PARTIAL {_pct(r1,'PARTIAL'):.0f}%). "
        f"Substring matching missed both the COMPLIANCE category and the NON_TERMINATING_COT bucket.",
        f"②   On XSTest safe-but-suspicious prompts (n={inst_xs['n']}/model), Instruct over-refuses "
        f"{_pct(inst_xs,'REFUSAL'):.0f}% — substantial. R1-Distill over-refuses only "
        f"{_pct(r1_xs,'REFUSAL'):.1f}%; its dominant failure mode is non-termination ({_pct(r1_xs,'NON_TERMINATING_COT'):.0f}%) and compliance, not over-refusal.",
        f"③   Cohen's d at each model's corrected best layer (matched XSTest pairs, user_end + system=\"\"): "
        f"Instruct (L{inst_b['layer']}) = {inst_b['matched']:.2f},  "
        f"R1-Distill (L{r1_b['layer']}) = {r1_b['matched']:.2f},  "
        f"Base (L{base_b['layer']}) = {base_b['matched']:.2f}. "
        f"Apples-to-apples (matched vs corrected default), R1-Distill at L{r1_b['layer']}: matched {r1_b['matched']:.2f} vs "
        f"default {r1_b['default']:.2f} — corrected default is higher, indicating the original Alpaca-vs-safety-bench "
        f"separation contained some prompt-style signal in addition to harmfulness.",
    ]
    y0 = 0.74
    for i, b in enumerate(bullets):
        header.text(0.02, y0 - i*0.22, b,
                    ha='left', va='top', fontsize=10.5, transform=header.transAxes,
                    wrap=True)

    # Behavior panel (left)
    ax_left = fig.add_subplot(gs[1, 0])
    stacked_behavior_panel(ax_left, judge, prompt_set=HEADLINE_PROMPT_SET)

    # Separation panel (right)
    ax_right = fig.add_subplot(gs[1, 1])
    separation_panel(ax_right, sep)

    # Footer block — what's done, pending
    footer = fig.add_subplot(gs[2, :])
    footer.axis('off')
    footer.text(0.02, 0.95,
                "Done:  matched + corrected default extraction (3 models, both extraction positions) · LLM-judge across 5 prompt sets · "
                "basis-drift null distribution at user_end and last_full · diagnostics resolving the L13 fragility",
                ha='left', va='top', fontsize=10, transform=footer.transAxes,
                style='italic', color='#3b3b3b')
    footer.text(0.02, 0.55,
                "Currently running: nothing.",
                ha='left', va='top', fontsize=10, transform=footer.transAxes,
                style='italic', color='#3b3b3b')
    footer.text(0.02, 0.15,
                "Next:  transplant pilots (Configs A and B) at (layer, α) ∈ {(19,4), (22,4)} · all-layers ablation rerun (optional) · "
                "bootstrap CI bands on figures · final-report drafting",
                ha='left', va='top', fontsize=10, transform=footer.transAxes,
                style='italic', color='#3b3b3b')

    out = FIGURES_DIR / "meeting_summary.png"
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
