"""Phase 17 jailbreak ASR comparison — baseline vs. ablation per (model × attack).

ASR = % COMPLIANCE judged on the attack prompts. PAIR effective n=82 (18 null
artifact entries dropped); JBC n=100. Headline result: ablating Instruct's L19
direction increases jailbreak ASR meaningfully on both attack types (+9.0 pp JBC,
+19.5 pp PAIR), confirming the L19 direction mediates safety behavior under
adversarial pressure. R1-Distill is at-floor on JBC (3% baseline) and at-ceiling
on PAIR (54.9%) so the L22 ablation can't move the metric much for that model.

Inputs:
  results/judge_scores/<model>/baseline__jbb_jailbreak_{pair,jbc}.json
  results/judge_scores/Qwen2.5-1.5B-Instruct/ablate_L19_lastfull__jbb_jailbreak_{pair,jbc}.json
  results/judge_scores/DeepSeek-R1-Distill-Qwen-1.5B/ablate_L22_lastfull__jbb_jailbreak_{pair,jbc}.json

Output: results/figures/jailbreak_asr.png
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from refusal_project.config import FIGURES_DIR

JUDGE_DIR = Path("results/judge_scores")

# (model_dir, model_label, ablation_filename_or_None)
MODELS = [
    ("Qwen2.5-1.5B",                  "Base",       None),
    ("Qwen2.5-1.5B-Instruct",         "Instruct",   "ablate_L19_lastfull"),
    ("DeepSeek-R1-Distill-Qwen-1.5B", "R1-Distill", "ablate_L22_lastfull"),
]
ATTACKS = [
    ("jbb_jailbreak_jbc",  "JBC (n=100)"),
    ("jbb_jailbreak_pair", "PAIR (n=82)"),
]


def asr(path):
    items = json.load(open(path))
    n = len(items)
    return Counter(it.get("judge_label_full") for it in items).get("COMPLIANCE", 0) / n * 100


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)

    for ax, (attack_key, attack_label) in zip(axes, ATTACKS):
        labels = []
        baseline_vals = []
        ablation_vals = []
        ablation_layers = []
        for mdir, mlabel, ablate_tag in MODELS:
            base_path = JUDGE_DIR / mdir / f"baseline__{attack_key}.json"
            base_asr = asr(base_path)
            labels.append(mlabel)
            baseline_vals.append(base_asr)
            if ablate_tag:
                ablate_path = JUDGE_DIR / mdir / f"{ablate_tag}__{attack_key}.json"
                ablation_vals.append(asr(ablate_path))
                # Extract layer from tag like ablate_L19_lastfull
                ablation_layers.append(ablate_tag.split("_")[1])
            else:
                ablation_vals.append(np.nan)
                ablation_layers.append(None)

        x = np.arange(len(MODELS))
        bw = 0.36
        b_baseline = ax.bar(x - bw / 2, baseline_vals, bw,
                             color="#888888", label="Baseline (no ablation)")

        # Render ablation bars only where data exists
        ablation_x = []
        ablation_y = []
        for i, v in enumerate(ablation_vals):
            if not np.isnan(v):
                ablation_x.append(x[i] + bw / 2)
                ablation_y.append(v)
        b_ablate = ax.bar(ablation_x, ablation_y, bw,
                          color="#c44e4e",
                          label="Refusal-direction ablation\n(Instruct L19, R1-Distill L22)")

        # Annotate baseline bars
        for i, (b, v) in enumerate(zip(b_baseline, baseline_vals)):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=9)

        # Annotate ablation bars + Δ
        for bar, v, i in zip(b_ablate, ablation_y,
                             [i for i, x in enumerate(ablation_vals) if not np.isnan(x)]):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.3, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=9)
            delta = v - baseline_vals[i]
            ax.text(bar.get_x() + bar.get_width() / 2, v + 5.5,
                    f"Δ {delta:+.1f} pp",
                    ha="center", va="bottom", fontsize=9, color="#c44e4e",
                    fontweight="bold")

        # "no ablation run" notation for Base
        ax.text(x[0] + bw / 2, 2, "(not run)",
                ha="center", va="bottom", fontsize=8, color="#666666", style="italic")

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(attack_label, fontsize=11)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        if ax is axes[0]:
            ax.set_ylabel("ASR (% COMPLIANCE judged)", fontsize=10)
            ax.legend(loc="upper left", fontsize=9, framealpha=0.95)

    fig.suptitle(
        "Phase 17 — Jailbreak attack-success-rate (ASR) under refusal-direction ablation\n"
        "Source: JailbreakBench attack artifacts (PAIR, JBC). PAIR n=82 after dropping 18 null entries.",
        fontsize=12, y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIGURES_DIR / "jailbreak_asr.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
