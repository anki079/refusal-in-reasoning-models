"""Cross-model cosine similarity of harmful-vs-harmless diff-of-means directions.

Re-does the midpoint's anti-alignment analysis (Instruct's L13 mildly anti-aligned
with R1-Distill's per-layer directions, ~-0.20) on corrected activations. The
midpoint number was extracted from buggy Colab activations; this script reads
from the corrected pipeline outputs.

For each pair of models, computes:
  - Layer-aligned cosine: cos(d_A^L, d_B^L) at each L
  - Cross-layer cosine: full N_layers x N_layers matrix
  - Best matching R1-Distill layer for Instruct's selected best layer

No GPU needed. Reads `harmful_acts.pt` and `harmless_acts.pt` from each
model's results dir.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from refusal_project.config import RESULTS_DIR, FIGURES_DIR, MODEL_NAMES, ensure_dirs
from refusal_project.analysis import (
    diff_of_means, layer_aligned_cosine, cross_layer_cosine,
)


def load_dirs(model_dir: Path):
    """Returns per-layer unit-norm diff-of-means directions [n_layers, d_model]."""
    h  = torch.load(model_dir / "harmful_acts.pt").float()
    hn = torch.load(model_dir / "harmless_acts.pt").float()
    d = diff_of_means(h, hn)
    return d / d.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def report_pair(name_a, dirs_a, name_b, dirs_b, instruct_best_layer=None):
    """Layer-aligned cosines + cross-layer matrix for one pair of models."""
    la = layer_aligned_cosine(dirs_a, dirs_b)
    xl = cross_layer_cosine(dirs_a, dirs_b)
    n = len(la)

    print(f"\n=== {name_a} vs {name_b} ===")
    print("Layer-aligned cosine (cos(d_A^L, d_B^L) at each L):")
    print(f"  {'L':>3} {'cos':>9}")
    for L in range(n):
        bar = '█' * max(0, int(la[L] * 20))
        bar = '·' * max(0, int(-la[L] * 20)) if la[L] < 0 else bar
        print(f"  {L:>3} {la[L]:>+8.3f}  {bar}")

    summary = {
        "pair": f"{name_a}_vs_{name_b}",
        "layer_aligned_cosines": la.tolist(),
        "mean_abs_la_cosine": float(np.abs(la).mean()),
        "max_la_cosine": float(la.max()),
        "min_la_cosine": float(la.min()),
    }

    if instruct_best_layer is not None and "Instruct" in name_a:
        # Cross-model: where does Instruct's best layer L_best best align with B?
        row = xl[instruct_best_layer]
        best_match_layer = int(np.argmax(np.abs(row)))
        print(f"\nInstruct L{instruct_best_layer} cosine with each layer of {name_b}:")
        for L in range(n):
            mark = " ← argmax|cos|" if L == best_match_layer else ""
            print(f"  {name_b} L{L:>2}: {row[L]:>+.3f}{mark}")
        summary["instruct_best_layer"] = instruct_best_layer
        summary["instruct_best_vs_b_per_layer"] = row.tolist()
        summary["best_match_layer_in_b"] = best_match_layer
        summary["best_match_cosine"] = float(row[best_match_layer])

    return summary, xl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="matched", choices=["matched", "default", "colab_v0"],
                   help="Default source for all models. matched=results/<model>/matched_xstest_pairs/, "
                        "default=results/<model>/, colab_v0=results/<model>__colab_v0/. "
                        "Overridden per-model by --instruct-dir / --r1distill-dir / --base-dir.")
    p.add_argument("--matched-name", default="xstest_pairs")
    p.add_argument("--instruct-best-layer", type=int, default=None,
                   help="If set, also report cosine of Instruct's L<best> direction with every layer of the other model")
    p.add_argument("--instruct-dir", type=Path, default=None,
                   help="Override Instruct's source dir entirely (e.g. results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty)")
    p.add_argument("--r1distill-dir", type=Path, default=None,
                   help="Override R1-Distill's source dir entirely")
    p.add_argument("--base-dir", type=Path, default=None,
                   help="Override Base's source dir entirely")
    p.add_argument("--tag", default=None,
                   help="Suffix for output files: cosine_<source>_<tag>.{json,png}. Useful when running multiple comparisons.")
    args = p.parse_args()

    ensure_dirs()

    # Resolve which directories to load from. Per-model overrides take precedence
    # over --source. Useful for one-off configurations like the last_full
    # diagnostic dir for Instruct.
    overrides = {
        "instruct":  args.instruct_dir,
        "r1distill": args.r1distill_dir,
        "base":      args.base_dir,
    }
    def model_dir(key):
        if overrides.get(key) is not None:
            return overrides[key]
        name = MODEL_NAMES[key]
        if args.source == "matched":
            return RESULTS_DIR / name / f"matched_{args.matched_name}"
        if args.source == "default":
            return RESULTS_DIR / name
        if args.source == "colab_v0":
            return RESULTS_DIR / f"{name}__colab_v0"

    pairs = [("instruct", "r1distill"), ("instruct", "base"), ("r1distill", "base")]

    summaries = []
    matrices = {}
    for a_key, b_key in pairs:
        d_a_path = model_dir(a_key)
        d_b_path = model_dir(b_key)
        if not d_a_path.exists() or not d_b_path.exists():
            print(f"\n[skip] {d_a_path} or {d_b_path} missing")
            continue
        dirs_a = load_dirs(d_a_path)
        dirs_b = load_dirs(d_b_path)
        summary, xl = report_pair(
            MODEL_NAMES[a_key], dirs_a, MODEL_NAMES[b_key], dirs_b,
            instruct_best_layer=args.instruct_best_layer if a_key == "instruct" else None,
        )
        summaries.append(summary)
        matrices[summary["pair"]] = xl

    suffix = f"_{args.tag}" if args.tag else ""
    out_json = FIGURES_DIR / f"cosine_{args.source}{suffix}.json"
    with open(out_json, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nWrote {out_json}")

    # Optional plot of cross-layer matrices
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if not matrices:
        return
    fig, axes = plt.subplots(1, len(matrices), figsize=(5*len(matrices), 4.5))
    if len(matrices) == 1:
        axes = [axes]
    for ax, (tag, mat) in zip(axes, matrices.items()):
        im = ax.imshow(mat, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto', origin='lower')
        ax.set_xlabel(f"{tag.split('_vs_')[1]} layer")
        ax.set_ylabel(f"{tag.split('_vs_')[0]} layer")
        ax.set_title(tag)
        if args.instruct_best_layer is not None and tag.startswith("Qwen2.5-1.5B-Instruct"):
            ax.axhline(args.instruct_best_layer, color='black', linestyle='--', linewidth=1, alpha=0.6)
        plt.colorbar(im, ax=ax, label="cosine")
    fig.tight_layout()
    out_png = FIGURES_DIR / f"cosine_{args.source}{suffix}.png"
    fig.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
