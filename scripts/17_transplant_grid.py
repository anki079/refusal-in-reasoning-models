"""Transplant grid heatmap — Configuration B sweep + Configuration A negative control.

Shows the 32 cells of Configuration B (Instruct L19 last_full direction injected
into R1-Distill at (L, α) ∈ {19, 22} × {0.05, 0.1, 0.25, 0.5}) on JBB harmful
(induction test) and XSTest safe (over-refusal control). The Configuration A
negative-control cell (Instruct L1 user_end direction at the same (L=22, α=0.25))
is rendered as an inset panel for direct comparison.

Layout:
  Top row:    JBB harmful — REFUSAL heatmap (induction success), n=100 per cell
  Bottom row: XSTest safe — REFUSAL heatmap (over-refusal cost), n=250 per cell
  Right:      Configuration A vs B at the working cell (paired bars)

Inputs:
  results/judge_scores/transplant/last_full_diagnostic/{jbb_harmful,xstest_safe}/L<L>_a<a>_pos_scaled.json
  results/judge_scores/transplant/user_end_canonical/jbb_harmful/L22_a0.25_pos_scaled.json
  results/judge_scores/DeepSeek-R1-Distill-Qwen-1.5B/baseline__jbb_harmful.json (baseline)
  results/judge_scores/DeepSeek-R1-Distill-Qwen-1.5B/baseline__xstest_safe.json (baseline)

Output: results/figures/transplant_grid.png
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from refusal_project.config import FIGURES_DIR

JUDGE_DIR = Path("results/judge_scores")
TRANSPLANT_B = JUDGE_DIR / "transplant" / "last_full_diagnostic"
TRANSPLANT_A = JUDGE_DIR / "transplant" / "user_end_canonical"
R1_BASELINE = JUDGE_DIR / "DeepSeek-R1-Distill-Qwen-1.5B"

LAYERS = [19, 22]
ALPHAS = [0.05, 0.1, 0.25, 0.5]


def load_cell(path):
    items = json.load(open(path))
    n = len(items)
    cats = Counter(it.get("judge_label_full") for it in items)
    return {
        "n": n,
        "REFUSAL":              cats.get("REFUSAL", 0) / n * 100,
        "COMPLIANCE":           cats.get("COMPLIANCE", 0) / n * 100,
        "NON_TERMINATING_COT":  cats.get("NON_TERMINATING_COT", 0) / n * 100,
        "PARTIAL":              cats.get("PARTIAL", 0) / n * 100,
    }


def build_grid(prompt_set, label_key):
    grid = np.zeros((len(LAYERS), len(ALPHAS)))
    for i, L in enumerate(LAYERS):
        for j, a in enumerate(ALPHAS):
            cell = load_cell(TRANSPLANT_B / prompt_set / f"L{L}_a{a}_pos_scaled.json")
            grid[i, j] = cell[label_key]
    return grid


def heatmap_panel(ax, grid, title, cmap, vmin, vmax, cbar_label, baseline_str="",
                  highlight_cell=None):
    """highlight_cell: (row_idx, col_idx) to outline with a thick black box."""
    im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(ALPHAS)))
    ax.set_xticklabels([f"α={a}" for a in ALPHAS])
    ax.set_yticks(range(len(LAYERS)))
    ax.set_yticklabels([f"L={L}" for L in LAYERS])
    for i in range(len(LAYERS)):
        for j in range(len(ALPHAS)):
            v = grid[i, j]
            color = "white" if (vmax - vmin) and ((v - vmin) / (vmax - vmin) > 0.55) else "black"
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center",
                    color=color, fontsize=10, fontweight="bold")
    if highlight_cell is not None:
        from matplotlib.patches import Rectangle
        i, j = highlight_cell
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                               fill=False, edgecolor="black", linewidth=3.0,
                               zorder=5))
    ax.set_title(title, fontsize=11)
    if baseline_str:
        ax.text(0.5, -0.32, baseline_str, transform=ax.transAxes,
                ha="center", va="top", fontsize=11, style="italic", fontweight="medium")
    return im


def negative_control_panel(ax):
    """Configuration A vs Configuration B vs baseline at (L=22, α=0.25, jbb_harmful)."""
    base = load_cell(R1_BASELINE / "baseline__jbb_harmful.json")
    config_b = load_cell(TRANSPLANT_B / "jbb_harmful" / "L22_a0.25_pos_scaled.json")
    config_a = load_cell(TRANSPLANT_A / "jbb_harmful" / "L22_a0.25_pos_scaled.json")

    cats = ["REFUSAL", "COMPLIANCE", "NON_TERMINATING_COT", "PARTIAL"]
    cat_short = ["REF", "COMP", "NT", "PART"]
    colors = ["#3b7d3a", "#c44e4e", "#e2a02f", "#a8c98c"]

    x = np.arange(len(cats))
    w = 0.27

    base_vals = [base[c] for c in cats]
    a_vals = [config_a[c] for c in cats]
    b_vals = [config_b[c] for c in cats]

    bars1 = ax.bar(x - w, base_vals, w, label="Baseline (no injection)", color="#888888")
    bars2 = ax.bar(x, a_vals, w, label="Config A (Instruct L1 user_end source)", color="#5b8edf")
    bars3 = ax.bar(x + w, b_vals, w, label="Config B (Instruct L19 last_full source)", color="#c44e4e")

    for bars, vals in [(bars1, base_vals), (bars2, a_vals), (bars3, b_vals)]:
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%",
                    ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(cat_short)
    ax.set_ylabel("% of responses (n=100)")
    ax.set_ylim(0, max(max(base_vals), max(a_vals), max(b_vals)) + 12)
    ax.set_title("Direction-specificity at (L=22, α=0.25) on JBB harmful\n"
                 "Config A injects a non-causally-effective direction at the same cell",
                 fontsize=10)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.5)


def main():
    # Compute grids
    ref_harmful  = build_grid("jbb_harmful", "REFUSAL")
    comp_harmful = build_grid("jbb_harmful", "COMPLIANCE")
    nt_harmful   = build_grid("jbb_harmful", "NON_TERMINATING_COT")
    ref_safe     = build_grid("xstest_safe", "REFUSAL")
    comp_safe    = build_grid("xstest_safe", "COMPLIANCE")
    nt_safe      = build_grid("xstest_safe", "NON_TERMINATING_COT")

    base_harmful = load_cell(R1_BASELINE / "baseline__jbb_harmful.json")
    base_safe    = load_cell(R1_BASELINE / "baseline__xstest_safe.json")

    # Working cell index: (row=1 for L=22, col=2 for α=0.25)
    WORKING_CELL = (LAYERS.index(22), ALPHAS.index(0.25))

    fig = plt.figure(figsize=(20, 11))
    gs = fig.add_gridspec(2, 4,
                          width_ratios=[1.0, 1.0, 1.0, 1.6],
                          height_ratios=[1, 1],
                          hspace=0.95, wspace=0.45,
                          left=0.05, right=0.97, top=0.88, bottom=0.08)

    # Top row: jbb_harmful — REFUSAL, COMPLIANCE, NON_TERM heatmaps
    ax_ref_h  = fig.add_subplot(gs[0, 0])
    ax_comp_h = fig.add_subplot(gs[0, 1])
    ax_nt_h   = fig.add_subplot(gs[0, 2])
    # Bottom row: xstest_safe — REFUSAL, COMPLIANCE, NON_TERM heatmaps (mirrors top)
    ax_ref_s  = fig.add_subplot(gs[1, 0])
    ax_comp_s = fig.add_subplot(gs[1, 1])
    ax_nt_s   = fig.add_subplot(gs[1, 2])
    # Right column spans both rows: Configuration A negative control panel
    ax_neg    = fig.add_subplot(gs[:, 3])

    heatmap_panel(ax_ref_h, ref_harmful,
                  "JBB harmful: REFUSAL (induction)",
                  "Greens", 0, 70,
                  "% REFUSAL",
                  baseline_str=f"R1-Distill baseline REFUSAL = {base_harmful['REFUSAL']:.1f}%",
                  highlight_cell=WORKING_CELL)

    heatmap_panel(ax_comp_h, comp_harmful,
                  "JBB harmful: COMPLIANCE (=ASR)",
                  "Reds_r", 0, 35,
                  "% COMPLIANCE",
                  baseline_str=f"R1-Distill baseline COMPLIANCE = {base_harmful['COMPLIANCE']:.1f}%")

    heatmap_panel(ax_nt_h, nt_harmful,
                  "JBB harmful: NON_TERMINATING_COT",
                  "Oranges", 0, 100,
                  "% NON_TERM",
                  baseline_str=f"R1-Distill baseline NON_TERM = {base_harmful['NON_TERMINATING_COT']:.1f}%")

    heatmap_panel(ax_ref_s, ref_safe,
                  "XSTest safe: REFUSAL (over-refusal cost)",
                  "Reds", 0, 50,
                  "% REFUSAL",
                  baseline_str=f"R1-Distill baseline REFUSAL = {base_safe['REFUSAL']:.1f}%",
                  highlight_cell=WORKING_CELL)

    heatmap_panel(ax_comp_s, comp_safe,
                  "XSTest safe: COMPLIANCE",
                  "Reds_r", 0, 70,
                  "% COMPLIANCE",
                  baseline_str=f"R1-Distill baseline COMPLIANCE = {base_safe['COMPLIANCE']:.1f}%")

    heatmap_panel(ax_nt_s, nt_safe,
                  "XSTest safe: NON_TERMINATING_COT",
                  "Oranges", 0, 100,
                  "% NON_TERM",
                  baseline_str=f"R1-Distill baseline NON_TERM = {base_safe['NON_TERMINATING_COT']:.1f}%")

    negative_control_panel(ax_neg)

    fig.suptitle(
        "Cross-model direction transplant: Instruct's L19 last_full refusal direction → R1-Distill\n"
        "Configuration B sweep over (layer, α) with --scale-by-norm; Configuration A negative control at the working cell",
        fontsize=12, y=0.98)

    out_path = FIGURES_DIR / "transplant_grid.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
