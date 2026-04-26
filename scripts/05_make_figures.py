"""Regenerate Figures 1 (separation) and 2 (representation vs causal) from
saved tensors, using the corrected Cohen's-d-along-direction metric."""
import torch
import matplotlib.pyplot as plt

from refusal_project.config import RESULTS_DIR, FIGURES_DIR, MODEL_NAMES, ensure_dirs
from refusal_project.analysis import raw_separation, cohens_d_along_direction


def load_acts(model_name):
    h  = torch.load(RESULTS_DIR / model_name / "harmful_acts.pt").float()
    hn = torch.load(RESULTS_DIR / model_name / "harmless_acts.pt").float()
    return h, hn


def main():
    ensure_dirs()
    bh, bhn = load_acts(MODEL_NAMES["base"])
    qh, qhn = load_acts(MODEL_NAMES["instruct"])
    dh, dhn = load_acts(MODEL_NAMES["r1distill"])
    layers = list(range(qh.shape[1]))

    # Figure 1: raw difference-of-means per layer. Scale-dependent — illustrates
    # the residual-stream norm gap across models and motivates the scale-invariant
    # metric in Figure 2.
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(layers, raw_separation(qh, qhn), label="Instruct",   marker='o', markersize=4, linewidth=2)
    ax.plot(layers, raw_separation(dh, dhn), label="R1-Distill", marker='s', markersize=4, linewidth=2)
    ax.plot(layers, raw_separation(bh, bhn), label="Base",       marker='^', markersize=4, linewidth=2, linestyle='--')
    ax.axvline(13, color='gray', linestyle=':', alpha=0.7)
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
    ax.plot(layers, cohens_d_along_direction(qh, qhn), label="Instruct",   marker='o', markersize=4, linewidth=2)
    ax.plot(layers, cohens_d_along_direction(dh, dhn), label="R1-Distill", marker='s', markersize=4, linewidth=2)
    ax.plot(layers, cohens_d_along_direction(bh, bhn), label="Base",       marker='^', markersize=4, linewidth=2, linestyle='--')
    ax.axhline(0.8, color='red', linestyle=':', alpha=0.4, label='|d|=0.8 (large effect)')
    ax.axvline(13, color='gray', linestyle=':', alpha=0.7)
    ax.set_xlabel("Layer"); ax.set_ylabel("Cohen's d along diff-of-means")
    ax.set_title("Representation: 1D Cohen's d along diff-of-means (scale-invariant)")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)

    ax = axes[1]
    ax.plot(layers, q_scores, label="Instruct",   marker='o', markersize=4, linewidth=2)
    ax.plot(layers, d_scores, label="R1-Distill", marker='s', markersize=4, linewidth=2)
    ax.plot(layers, b_scores, label="Base",       marker='^', markersize=4, linewidth=2, linestyle='--')
    ax.axvline(13, color='gray', linestyle=':', alpha=0.7)
    ax.set_xlabel("Layer"); ax.set_ylabel("Ablated refusal rate (harmful val)")
    ax.set_title("Causal: refusal after ablating candidate direction")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "representation_vs_causal.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {FIGURES_DIR / 'representation_vs_causal.png'}")


if __name__ == "__main__":
    main()
