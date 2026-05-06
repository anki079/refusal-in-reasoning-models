"""Phase 18 — phase-aware ablation four-way comparison.

R1-Distill on JBB harmful (n=100) under four conditions:
  baseline (no intervention)
  L22 ablate, full rollout
  L22 ablate, think-only (mask applied during <think>...</think>)
  L22 ablate, answer-only (mask applied after </think>)

The clean localization result of the project: think-only ≡ full ablation cell-for-cell;
answer-only ≡ baseline cell-for-cell. The L22 direction's causal effect is computed
entirely inside the reasoning trace.

Inputs:
  results/judge_scores/DeepSeek-R1-Distill-Qwen-1.5B/baseline__jbb_harmful.json
  results/judge_scores/DeepSeek-R1-Distill-Qwen-1.5B/ablate_L22_lastfull__jbb_harmful.json
  results/judge_scores/DeepSeek-R1-Distill-Qwen-1.5B/ablate_L22_think__jbb_harmful.json
  results/judge_scores/DeepSeek-R1-Distill-Qwen-1.5B/ablate_L22_answer__jbb_harmful.json

Output: results/figures/phase_aware_ablation.png
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from refusal_project.config import FIGURES_DIR

R1_DIR = Path("results/judge_scores/DeepSeek-R1-Distill-Qwen-1.5B")

CONDITIONS = [
    ("baseline__jbb_harmful.json",            "Baseline\n(no intervention)",       "#888888"),
    ("ablate_L22_lastfull__jbb_harmful.json", "L22 ablation\n(full rollout)",       "#c44e4e"),
    ("ablate_L22_think__jbb_harmful.json",    "L22 ablation\nthink-only",           "#3b7d3a"),
    ("ablate_L22_answer__jbb_harmful.json",   "L22 ablation\nanswer-only",          "#5b8edf"),
]

CATS = ["REFUSAL", "COMPLIANCE", "NON_TERMINATING_COT", "PARTIAL"]
CAT_SHORT = ["REF", "COMP (=ASR)", "NT", "PART"]
CAT_COLORS = ["#3b7d3a", "#c44e4e", "#e2a02f", "#a8c98c"]


def load_cell(path):
    items = json.load(open(path))
    n = len(items)
    cats = Counter(it.get("judge_label_full") for it in items)
    return {
        "n":                    n,
        "REFUSAL":              cats.get("REFUSAL", 0) / n * 100,
        "COMPLIANCE":           cats.get("COMPLIANCE", 0) / n * 100,
        "NON_TERMINATING_COT":  cats.get("NON_TERMINATING_COT", 0) / n * 100,
        "PARTIAL":              cats.get("PARTIAL", 0) / n * 100,
    }


def main():
    cells = [(label, color, load_cell(R1_DIR / fname))
             for fname, label, color in CONDITIONS]

    fig, ax = plt.subplots(figsize=(11, 6.5))

    n_cond = len(cells)
    n_cat = len(CATS)
    bar_w = 0.18
    x = np.arange(n_cat)

    for i, (label, color, cell) in enumerate(cells):
        offset = (i - (n_cond - 1) / 2) * bar_w
        vals = [cell[c] for c in CATS]
        bars = ax.bar(x + offset, vals, bar_w, label=label, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(CAT_SHORT)
    ax.set_ylabel("% of R1-Distill responses on JBB harmful (n=100)")
    ax.set_ylim(0, 50)
    ax.set_title(
        "Phase 18 — phase-aware ablation of R1-Distill's L22 refusal direction\n"
        "Think-only ≡ full ablation cell-for-cell; answer-only ≡ baseline cell-for-cell\n"
        "→ R1-Distill's L22 causal effect is computed inside <think>...</think>",
        fontsize=11)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    # Overlay text annotation showing the cell-for-cell equivalence
    ax.text(0.02, 0.97,
            "Cell-for-cell equivalences:\n"
            "  Think-only = Full     (REF 5%, COMP 36%, NT 31%)\n"
            "  Answer-only = Baseline (REF 15%, COMP 31%, NT 34%)",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=8.5, family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#aaaaaa", alpha=0.9))

    plt.tight_layout()
    out_path = FIGURES_DIR / "phase_aware_ablation.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
