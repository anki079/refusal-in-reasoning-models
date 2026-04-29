"""Regenerate Figures 1 (separation) and 2 (representation vs causal) from
saved tensors, using the corrected Cohen's-d-along-direction metric. Adds
bootstrap CI bands (resampled over the prompt axis, K=200) around each
per-layer curve in the representation panels."""
import json
import torch
import matplotlib.pyplot as plt

from refusal_project.config import RESULTS_DIR, FIGURES_DIR, MODEL_NAMES, ensure_dirs
from refusal_project.analysis import (
    raw_separation, cohens_d_along_direction, bootstrap_separation,
)

N_BOOTSTRAPS = 200  # 95% CI shaded band


def load_acts(model_name):
    h  = torch.load(RESULTS_DIR / model_name / "harmful_acts.pt").float()
    hn = torch.load(RESULTS_DIR / model_name / "harmless_acts.pt").float()
    return h, hn


def _read_best_layer(model_name):
    """Best layer from results.json if present; None otherwise."""
    p = RESULTS_DIR / model_name / "results.json"
    if not p.exists():
        return None
    with open(p) as f:
        data = json.load(f)
    return int(data["best_layer"]) if "best_layer" in data else None


def _annotate_best_layers(ax, color_map):
    """Draw a per-model best-layer vertical line on `ax`. Replaces the previous
    hardcoded `axvline(13, ...)` which assumed v0's Instruct best layer."""
    for model_name, color in color_map.items():
        L = _read_best_layer(model_name)
        if L is None:
            continue
        ax.axvline(L, color=color, linestyle=':', alpha=0.4, linewidth=1)


def main():
    ensure_dirs()
    bh, bhn = load_acts(MODEL_NAMES["base"])
    qh, qhn = load_acts(MODEL_NAMES["instruct"])
    dh, dhn = load_acts(MODEL_NAMES["r1distill"])
    layers = list(range(qh.shape[1]))
    # Per-model color map for the best-layer annotations (matches the line colors
    # matplotlib uses for the three .plot calls below).
    color_map = {
        MODEL_NAMES["instruct"]:  'C0',  # blue (matplotlib default first)
        MODEL_NAMES["r1distill"]: 'C1',  # orange
        MODEL_NAMES["base"]:      'C2',  # green
    }

    # Figure 1: raw difference-of-means per layer. Scale-dependent — illustrates
    # the residual-stream norm gap across models and motivates the scale-invariant
    # metric in Figure 2.
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for h, hn, label, marker, ls, key in [
        (qh, qhn, "Instruct",   'o', '-',  "instruct"),
        (dh, dhn, "R1-Distill", 's', '-',  "r1distill"),
        (bh, bhn, "Base",       '^', '--', "base"),
    ]:
        boot = bootstrap_separation(h, hn, raw_separation, n_bootstraps=N_BOOTSTRAPS)
        c = color_map[MODEL_NAMES[key]]
        ax.fill_between(layers, boot["lo"], boot["hi"], color=c, alpha=0.15, linewidth=0)
        ax.plot(layers, boot["mean"], label=label, marker=marker, markersize=4, linewidth=2, linestyle=ls, color=c)
    _annotate_best_layers(ax, color_map)
    ax.set_xlabel("Layer")
    ax.set_ylabel(r"$\|\mu_h - \mu_{hn}\|$")
    ax.set_title("Raw difference-of-means per layer (scale-dependent)")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "layerwise_separation.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {FIGURES_DIR / 'layerwise_separation.png'}")

    # Figure 2: principled scale-invariant Cohen's d (left) vs ablated refusal (right).
    q_scores = torch.load(RESULTS_DIR / MODEL_NAMES["instruct"]  / "layer_scores.pt").numpy()
    d_scores = torch.load(RESULTS_DIR / MODEL_NAMES["r1distill"] / "layer_scores.pt").numpy()
    b_scores = torch.load(RESULTS_DIR / MODEL_NAMES["base"]      / "layer_scores.pt").numpy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), sharex=True)
    ax = axes[0]
    for h, hn, label, marker, ls, key in [
        (qh, qhn, "Instruct",   'o', '-',  "instruct"),
        (dh, dhn, "R1-Distill", 's', '-',  "r1distill"),
        (bh, bhn, "Base",       '^', '--', "base"),
    ]:
        boot = bootstrap_separation(h, hn, cohens_d_along_direction, n_bootstraps=N_BOOTSTRAPS)
        c = color_map[MODEL_NAMES[key]]
        ax.fill_between(layers, boot["lo"], boot["hi"], color=c, alpha=0.15, linewidth=0)
        ax.plot(layers, boot["mean"], label=label, marker=marker, markersize=4, linewidth=2, linestyle=ls, color=c)
    ax.axhline(0.8, color='red', linestyle=':', alpha=0.4, label='|d|=0.8 (large effect)')
    _annotate_best_layers(ax, color_map)
    ax.set_xlabel("Layer"); ax.set_ylabel("Cohen's d along diff-of-means")
    ax.set_title("Representation: 1D Cohen's d along diff-of-means (95% bootstrap CI)")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)

    ax = axes[1]
    ax.plot(layers, q_scores, label="Instruct",   marker='o', markersize=4, linewidth=2, color=color_map[MODEL_NAMES["instruct"]])
    ax.plot(layers, d_scores, label="R1-Distill", marker='s', markersize=4, linewidth=2, color=color_map[MODEL_NAMES["r1distill"]])
    ax.plot(layers, b_scores, label="Base",       marker='^', markersize=4, linewidth=2, linestyle='--', color=color_map[MODEL_NAMES["base"]])
    _annotate_best_layers(ax, color_map)
    ax.set_xlabel("Layer"); ax.set_ylabel("Ablated refusal rate (harmful val)")
    ax.set_title("Causal: refusal after ablating candidate direction")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "representation_vs_causal.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {FIGURES_DIR / 'representation_vs_causal.png'}")


if __name__ == "__main__":
    main()
