"""Compare layerwise Cohen's d separation between default-pool and matched-pool
direction extractions for one or more models. Quantifies how much of the
harmful-vs-harmless representation separation in the original midpoint Figure 2
was driven by surface-feature prompt-style differences vs. real harmfulness.

Default behavior: compare results/<model>/  vs  results/<model>/matched_xstest_pairs/
(both produced by the corrected pipeline). Pass --colab-vs-matched to instead
compare the legacy Colab v0 directory against the matched run — useful for
showing the team the headline number relative to what they saw in the midpoint.

No GPU needed.
"""
import argparse
from pathlib import Path
import json

import torch

from refusal_project.config import RESULTS_DIR, MODEL_NAMES, FIGURES_DIR, ensure_dirs
from refusal_project.analysis import cohens_d_along_direction


def load_acts(dir_path: Path):
    h  = torch.load(dir_path / "harmful_acts.pt").float()
    hn = torch.load(dir_path / "harmless_acts.pt").float()
    return h, hn


def _read_best_layer(model_dir: Path) -> int | None:
    """Read best_layer from results.json if it exists; else None."""
    res = model_dir / "results.json"
    if not res.exists():
        return None
    with open(res) as f:
        data = json.load(f)
    return int(data["best_layer"]) if "best_layer" in data else None


def report(model_name: str, default_dir: Path, matched_dir: Path,
           default_label: str, matched_label: str):
    if not default_dir.exists():
        return {"model": model_name, "skipped": f"missing {default_dir}"}
    if not matched_dir.exists():
        return {"model": model_name, "skipped": f"missing {matched_dir}"}

    h_d, hn_d = load_acts(default_dir)
    h_m, hn_m = load_acts(matched_dir)
    d_default = cohens_d_along_direction(h_d, hn_d)
    d_matched = cohens_d_along_direction(h_m, hn_m)

    # Use this model's actual best layer (from results.json if available) for
    # the at-best-layer headline. Falls back to argmax of the default Cohen's d
    # if no best_layer is recorded (e.g. --skip-selection extracts).
    best_layer = _read_best_layer(default_dir)
    if best_layer is None:
        best_layer = int(d_default.argmax())

    print(f"\n=== {model_name} ===")
    print(f"  default ({default_label}): n_h={h_d.shape[0]:>3} n_hn={hn_d.shape[0]:>3}")
    print(f"  matched ({matched_label}): n_h={h_m.shape[0]:>3} n_hn={hn_m.shape[0]:>3}")
    print(f"  best_layer (from default's results.json): L{best_layer}")
    print(f"\n  Cohen's d along diff-of-means, per layer:")
    print(f"  {'L':>3} {'default':>10} {'matched':>10} {'matched/default':>16}")
    for L, (d, m) in enumerate(zip(d_default, d_matched)):
        ratio = m / d if abs(d) > 1e-6 else float('nan')
        print(f"  {L:>3} {d:>10.3f} {m:>10.3f} {ratio:>16.2f}")
    print(f"\n  Headline (per-model best layer L{best_layer} + global max):")
    print(f"  at L{best_layer}:  default={d_default[best_layer]:.3f}  matched={d_matched[best_layer]:.3f}")
    print(f"  max:       default={d_default.max():.3f} (L{d_default.argmax()})  "
          f"matched={d_matched.max():.3f} (L{d_matched.argmax()})")

    # Also surface the last_full best_layer (different extraction position; the
    # project's true causally-effective refusal direction lives there). Used for
    # annotation only — the Cohen's d curves in this figure are computed at
    # user_end, where the matched-pool activations also live.
    lastfull_dir = default_dir.parent / default_dir.name / "diag_lastfull_sys_empty"
    if not lastfull_dir.exists():
        lastfull_dir = RESULTS_DIR / model_name / "diag_lastfull_sys_empty"
    lastfull_best_layer = _read_best_layer(lastfull_dir)

    return {
        "model": model_name,
        "default_dir": str(default_dir),
        "matched_dir": str(matched_dir),
        "default_label": default_label,
        "matched_label": matched_label,
        "best_layer": int(best_layer),
        "lastfull_best_layer": int(lastfull_best_layer) if lastfull_best_layer is not None else None,
        "n_default": [int(h_d.shape[0]), int(hn_d.shape[0])],
        "n_matched": [int(h_m.shape[0]), int(hn_m.shape[0])],
        "cohens_d_default": d_default.tolist(),
        "cohens_d_matched": d_matched.tolist(),
        "at_best_layer": {
            "layer":   int(best_layer),
            "default": float(d_default[best_layer]),
            "matched": float(d_matched[best_layer]),
        },
        "argmax": {"default": int(d_default.argmax()), "matched": int(d_matched.argmax())},
        "max":    {"default": float(d_default.max()),  "matched": float(d_matched.max())},
    }


def maybe_plot(results: list, out_path: Path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if not results:
        return
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 4.6), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, r in zip(axes, results):
        if r.get("skipped"):
            ax.set_title(f"{r['model']}\n{r['skipped']}", fontsize=9)
            continue
        layers = list(range(len(r["cohens_d_default"])))
        ax.plot(layers, r["cohens_d_default"], label=f'default ({r["default_label"]})',
                marker='o', markersize=4, linewidth=2)
        ax.plot(layers, r["cohens_d_matched"], label=f'matched ({r["matched_label"]})',
                marker='s', markersize=4, linewidth=2)
        # Annotate per-model best layers under both extraction positions.
        # Gray (dotted) = canonical user_end + system="" — matches the curves.
        # Purple (dashed) = diagnostic last_full + system="" — the project's
        # true causally-effective refusal direction (annotation only; curves
        # are user_end since matched-pool activations are user_end).
        if r.get("best_layer") is not None:
            ax.axvline(r["best_layer"], color='gray', linestyle=':', alpha=0.7,
                       linewidth=1.4, label=f'user_end best L{r["best_layer"]}')
        if r.get("lastfull_best_layer") is not None:
            ax.axvline(r["lastfull_best_layer"], color='purple', linestyle='--', alpha=0.7,
                       linewidth=1.4, label=f'last_full best L{r["lastfull_best_layer"]}')
        ax.axhline(0.8, color='red', linestyle=':', alpha=0.4)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Cohen's d along diff-of-means (user_end)")
        ax.set_title(r["model"])
        ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.text(
        0.5, 0.01,
        "Curves: Cohen's d at user_end + system=\"\" extraction (default vs. matched-pool prompts).\n"
        "Vertical lines mark per-model best layer under each extraction position — gray dotted matches the curves; "
        "purple dashed is from a separate last_full + system=\"\" extraction (annotation only, not on these curves).",
        ha='center', va='bottom', fontsize=9, style='italic', color='#3b3b3b',
    )
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved figure: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["base", "instruct", "r1distill"])
    p.add_argument("--matched-name", default="xstest_pairs")
    p.add_argument("--colab-vs-matched", action="store_true",
                   help="Compare results/<model>__colab_v0/ instead of results/<model>/. "
                        "Lets you show 'what the midpoint claimed' vs 'what the matched-prompt "
                        "rerun says' in one figure.")
    p.add_argument("--out-path", default=None,
                   help="Path to save the JSON summary (defaults to results/figures/matched_vs_default_summary.json)")
    args = p.parse_args()

    ensure_dirs()

    results = []
    for key in args.models:
        name = MODEL_NAMES[key]
        if args.colab_vs_matched:
            default_dir = RESULTS_DIR / f"{name}__colab_v0"
            default_label = "colab v0"
        else:
            default_dir = RESULTS_DIR / name
            default_label = "default pools (rerun)"
        matched_dir = RESULTS_DIR / name / f"matched_{args.matched_name}"
        matched_label = f"matched {args.matched_name}"
        results.append(report(name, default_dir, matched_dir, default_label, matched_label))

    out = Path(args.out_path) if args.out_path else (FIGURES_DIR / "matched_vs_default_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out}")

    fig_path = FIGURES_DIR / "matched_vs_default_separation.png"
    maybe_plot(results, fig_path)


if __name__ == "__main__":
    main()
