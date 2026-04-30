"""Regenerate Figures 1 (separation) and 2 (representation vs causal) from
saved tensors, using the corrected Cohen's-d-along-direction metric. Adds
bootstrap CI bands (resampled over the prompt axis, K=200) around each
per-layer curve in the representation panels.

This version shows BOTH the canonical user_end + system="" extraction AND the
diagnostic last_full + system="" extraction side-by-side. The user_end view is
what the canonical Arditi-style pipeline produces (and is the layer the
selection procedure picks); the last_full view recovers the project's true
causally-effective refusal directions (Instruct L19 with 94-pp ablation;
R1-Distill L22 with full ablation; Base L15 noise-level only). Showing both
is necessary because the user_end ablation curve alone (Instruct never below
87.5%) reads as "no localized refusal mechanism" whereas the last_full curve
shows the dramatic dips that are the project's central causal evidence.
"""
import json
import torch
import matplotlib.pyplot as plt

from refusal_project.config import RESULTS_DIR, FIGURES_DIR, MODEL_NAMES, ensure_dirs
from refusal_project.analysis import (
    raw_separation, cohens_d_along_direction, bootstrap_separation,
)

N_BOOTSTRAPS = 200  # 95% CI shaded band

# Where each extraction's tensors live, relative to RESULTS_DIR / model_name.
USEREND_SUBDIR  = ""                          # canonical: tensors in model dir
LASTFULL_SUBDIR = "diag_lastfull_sys_empty"   # diagnostic last_full extraction


def _path(model_name, subdir, fname):
    base = RESULTS_DIR / model_name
    if subdir:
        base = base / subdir
    return base / fname


def _load_acts(model_name, subdir):
    h  = torch.load(_path(model_name, subdir, "harmful_acts.pt")).float()
    hn = torch.load(_path(model_name, subdir, "harmless_acts.pt")).float()
    return h, hn


def _read_best_layer(model_name, subdir):
    p = _path(model_name, subdir, "results.json")
    if not p.exists():
        return None
    with open(p) as f:
        data = json.load(f)
    return int(data["best_layer"]) if "best_layer" in data else None


def _annotate_best_layers(ax, model_names, color_map, subdir, linestyle=':'):
    for m in model_names:
        L = _read_best_layer(m, subdir)
        if L is None:
            continue
        ax.axvline(L, color=color_map[m], linestyle=linestyle, alpha=0.45, linewidth=1.2)


def _curve_panel(ax, models_specs, color_map, metric_fn, ylabel, title, subdir):
    """Plot one separation-metric panel (raw norm OR Cohen's d) for one
    extraction position (user_end or last_full).
    models_specs is a list of (model_name, label, marker, linestyle, color_key).
    """
    layers_set = False
    for model_name, label, marker, ls, key in models_specs:
        h, hn = _load_acts(model_name, subdir)
        if not layers_set:
            layers = list(range(h.shape[1]))
            layers_set = True
        boot = bootstrap_separation(h, hn, metric_fn, n_bootstraps=N_BOOTSTRAPS)
        c = color_map[model_name]
        ax.fill_between(layers, boot["lo"], boot["hi"], color=c, alpha=0.15, linewidth=0)
        ax.plot(layers, boot["mean"], label=label, marker=marker, markersize=4,
                linewidth=2, linestyle=ls, color=c)
    _annotate_best_layers(ax, [s[0] for s in models_specs], color_map, subdir)
    ax.set_xlabel("Layer")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)


def _ablation_panel(ax, models_specs, color_map, subdir, title):
    """Right-panel: per-layer ablation rate (harmful val) under one extraction.
    Best-layer vertical line marked per model.
    """
    layers_set = False
    for model_name, label, marker, ls, _ in models_specs:
        scores = torch.load(_path(model_name, subdir, "layer_scores.pt")).numpy()
        if not layers_set:
            layers = list(range(len(scores)))
            layers_set = True
        ax.plot(layers, scores, label=label, marker=marker, markersize=4,
                linewidth=2, linestyle=ls, color=color_map[model_name])
    _annotate_best_layers(ax, [s[0] for s in models_specs], color_map, subdir)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Ablated refusal rate (harmful val)")
    ax.set_title(title)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)


def main():
    ensure_dirs()

    color_map = {
        MODEL_NAMES["instruct"]:  'C0',
        MODEL_NAMES["r1distill"]: 'C1',
        MODEL_NAMES["base"]:      'C2',
    }
    # (model_name, label, marker, linestyle, key)
    models_specs = [
        (MODEL_NAMES["instruct"],  "Instruct",   'o', '-',  "instruct"),
        (MODEL_NAMES["r1distill"], "R1-Distill", 's', '-',  "r1distill"),
        (MODEL_NAMES["base"],      "Base",       '^', '--', "base"),
    ]

    # Figure 1: raw difference-of-means norm per layer, top user_end / bottom last_full.
    fig, axes = plt.subplots(2, 1, figsize=(8, 8.4), sharex=True)
    _curve_panel(
        axes[0], models_specs, color_map, raw_separation,
        ylabel=r"$\|\mu_h - \mu_{hn}\|$",
        title="Raw difference-of-means per layer — user_end + system=\"\" (canonical)",
        subdir=USEREND_SUBDIR,
    )
    _curve_panel(
        axes[1], models_specs, color_map, raw_separation,
        ylabel=r"$\|\mu_h - \mu_{hn}\|$",
        title="Raw difference-of-means per layer — last_full + system=\"\" (diagnostic)",
        subdir=LASTFULL_SUBDIR,
    )
    plt.tight_layout()
    out1 = FIGURES_DIR / "layerwise_separation.png"
    plt.savefig(out1, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {out1}")

    # Figure 2: 2x2 grid. Rows = extraction position. Cols = (Cohen's d, ablation).
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.4), sharex=True)

    # Top row — user_end
    _curve_panel(
        axes[0, 0], models_specs, color_map, cohens_d_along_direction,
        ylabel="Cohen's d along diff-of-means",
        title="Representation under user_end (canonical) — 1D Cohen's d (95% CI)",
        subdir=USEREND_SUBDIR,
    )
    axes[0, 0].axhline(0.8, color='red', linestyle=':', alpha=0.4, label='|d|=0.8')
    axes[0, 0].legend(fontsize=9)

    _ablation_panel(
        axes[0, 1], models_specs, color_map, USEREND_SUBDIR,
        title="Causal under user_end — refusal after ablating per-layer direction",
    )

    # Bottom row — last_full
    _curve_panel(
        axes[1, 0], models_specs, color_map, cohens_d_along_direction,
        ylabel="Cohen's d along diff-of-means",
        title="Representation under last_full (diagnostic) — 1D Cohen's d (95% CI)",
        subdir=LASTFULL_SUBDIR,
    )
    axes[1, 0].axhline(0.8, color='red', linestyle=':', alpha=0.4, label='|d|=0.8')
    axes[1, 0].legend(fontsize=9)

    _ablation_panel(
        axes[1, 1], models_specs, color_map, LASTFULL_SUBDIR,
        title="Causal under last_full — refusal after ablating per-layer direction",
    )

    plt.tight_layout()
    out2 = FIGURES_DIR / "representation_vs_causal.png"
    plt.savefig(out2, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved {out2}")


if __name__ == "__main__":
    main()
