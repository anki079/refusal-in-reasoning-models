"""Null-distribution basis-drift control for cross-model cosine similarity.

Question: cos(model A's refusal direction at A's best layer, model B's refusal
direction at B's best layer) is some number — say +0.49 in our user_end runs,
or whatever it is at last_full. Is that cosine a meaningful claim about the
refusal direction specifically, or is it just what cross-model cosines look
like for ANY direction defined on these two models, due to basis drift through
Math-1.5B continued pretraining + R1 SFT?

Method (per team review feedback): K random binary partitions of the prompt
set. For each partition, compute each model's diff-of-means direction at its
target layer between the two halves. The directions have no semantic meaning
— they're random contrasts. Compute the cross-model cosine of each random
direction pair. The resulting distribution of K cosines is the null: what
cosines look like for non-refusal directions across these two models at these
layers.

Compare the refusal-direction cosine to this null.
- If refusal cosine falls outside the null distribution: meaningful signal.
- If it falls inside: refusal cosine is just basis drift, not interpretable
  as a claim about the refusal direction specifically.

Key implementation note: the SAME permutation is used for both models. This
isolates "what happens when you compute a direction across this random split
in each model" without confounding by different splits.

Inputs (read from corrected pipeline artifacts):
- <model_dir>/harmful_acts.pt   shape [n_prompts, n_layers, d_model]
- <model_dir>/harmless_acts.pt  shape [n_prompts, n_layers, d_model]
- <model_dir>/results.json (contains best_layer)  — OR pass --layer-X explicitly

Output: results/basis_drift_null/<pair_tag>.json with the null distribution
and the refusal-direction cosine for comparison. Optionally a histogram PNG.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from refusal_project.config import RESULTS_DIR, MODEL_NAMES, ensure_dirs


def diff_of_means_direction(acts_a: torch.Tensor, acts_b: torch.Tensor,
                            layer: int) -> torch.Tensor:
    """Unit-norm difference-of-means at a specific layer."""
    diff = acts_a[:, layer, :].mean(0) - acts_b[:, layer, :].mean(0)
    return diff / diff.norm().clamp(min=1e-8)


def resolve_best_layer(model_dir: Path, override: int | None) -> int:
    if override is not None:
        return int(override)
    res_path = model_dir / "results.json"
    if not res_path.exists():
        raise SystemExit(
            f"{res_path} missing (likely --skip-selection extract). "
            f"Pass --layer-a / --layer-b explicitly."
        )
    with open(res_path) as f:
        return int(json.load(f)["best_layer"])


def basis_drift_control(model_a_dir: Path, model_b_dir: Path,
                        layer_a: int | None = None, layer_b: int | None = None,
                        n_partitions: int = 20, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)

    a_h  = torch.load(model_a_dir / "harmful_acts.pt").float()
    a_hn = torch.load(model_a_dir / "harmless_acts.pt").float()
    b_h  = torch.load(model_b_dir / "harmful_acts.pt").float()
    b_hn = torch.load(model_b_dir / "harmless_acts.pt").float()

    layer_a = resolve_best_layer(model_a_dir, layer_a)
    layer_b = resolve_best_layer(model_b_dir, layer_b)

    if a_h.shape[0] != b_h.shape[0] or a_hn.shape[0] != b_hn.shape[0]:
        raise SystemExit(
            f"Prompt counts disagree across models. A: harmful={a_h.shape[0]} "
            f"harmless={a_hn.shape[0]}; B: harmful={b_h.shape[0]} "
            f"harmless={b_hn.shape[0]}. Both models must have been run on the "
            f"same prompt set (e.g. both default-pool, or both matched)."
        )

    d_a_refusal = diff_of_means_direction(a_h, a_hn, layer_a)
    d_b_refusal = diff_of_means_direction(b_h, b_hn, layer_b)
    refusal_cosine = float(torch.nn.functional.cosine_similarity(
        d_a_refusal.unsqueeze(0), d_b_refusal.unsqueeze(0), dim=-1
    ).item())

    a_pooled = torch.cat([a_h, a_hn], dim=0)
    b_pooled = torch.cat([b_h, b_hn], dim=0)
    n = a_pooled.shape[0]
    half = n // 2

    null_cosines = []
    for _ in range(n_partitions):
        perm = rng.permutation(n)
        a1, a2 = a_pooled[perm[:half]], a_pooled[perm[half:2 * half]]
        b1, b2 = b_pooled[perm[:half]], b_pooled[perm[half:2 * half]]
        d_a = diff_of_means_direction(a1, a2, layer_a)
        d_b = diff_of_means_direction(b1, b2, layer_b)
        cos_k = float(torch.nn.functional.cosine_similarity(
            d_a.unsqueeze(0), d_b.unsqueeze(0), dim=-1
        ).item())
        null_cosines.append(cos_k)

    null_arr = np.array(null_cosines)
    p2_5  = float(np.percentile(null_arr, 2.5))
    p97_5 = float(np.percentile(null_arr, 97.5))

    return {
        "model_a": model_a_dir.name,
        "model_b": model_b_dir.name,
        "model_a_dir": str(model_a_dir),
        "model_b_dir": str(model_b_dir),
        "model_a_layer": layer_a,
        "model_b_layer": layer_b,
        "n_prompts_pooled": int(n),
        "n_partitions": n_partitions,
        "seed": seed,
        "refusal_direction_cosine": refusal_cosine,
        "null_cosines": null_cosines,
        "null_mean": float(null_arr.mean()),
        "null_std": float(null_arr.std()),
        "null_min": float(null_arr.min()),
        "null_max": float(null_arr.max()),
        "null_p2_5": p2_5,
        "null_p97_5": p97_5,
        "refusal_inside_null_95ci": bool(p2_5 <= refusal_cosine <= p97_5),
        "refusal_minus_null_mean": float(refusal_cosine - null_arr.mean()),
    }


def report(result: dict):
    r = result
    print(f"\n=== {r['model_a']} (L{r['model_a_layer']}) vs {r['model_b']} (L{r['model_b_layer']}) ===")
    print(f"  n prompts pooled: {r['n_prompts_pooled']}, partitions: {r['n_partitions']}, seed: {r['seed']}")
    print(f"  Refusal-direction cosine:  {r['refusal_direction_cosine']:+.3f}")
    print(f"  Null distribution:")
    print(f"    mean ± std:              {r['null_mean']:+.3f} ± {r['null_std']:.3f}")
    print(f"    range:                   [{r['null_min']:+.3f}, {r['null_max']:+.3f}]")
    print(f"    95% CI (p2.5, p97.5):    [{r['null_p2_5']:+.3f}, {r['null_p97_5']:+.3f}]")
    delta = r['refusal_minus_null_mean']
    inside = r['refusal_inside_null_95ci']
    if inside:
        print(f"  → INSIDE 95% CI of null. Refusal cos ({r['refusal_direction_cosine']:+.3f}) "
              f"is consistent with basis drift; cross-model interpretation requires caution.")
    else:
        side = "above" if delta > 0 else "below"
        print(f"  → OUTSIDE 95% CI of null ({side}). Δ from null mean = {delta:+.3f}. "
              f"Refusal cos is meaningfully different from random direction baseline.")


def maybe_plot(results: list[dict], out_path: Path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, r in zip(axes, results):
        ax.hist(r['null_cosines'], bins=15, alpha=0.6, color='steelblue', edgecolor='white',
                label=f'null (k={r["n_partitions"]})')
        ax.axvline(r['refusal_direction_cosine'], color='crimson', linewidth=2.5,
                   label=f'refusal cos = {r["refusal_direction_cosine"]:+.3f}')
        ax.axvspan(r['null_p2_5'], r['null_p97_5'], color='steelblue', alpha=0.15,
                   label='null 95% CI')
        ax.set_xlabel(f'cross-model cosine\n({r["model_a"]} L{r["model_a_layer"]} vs '
                      f'{r["model_b"]} L{r["model_b_layer"]})', fontsize=9)
        ax.set_title(f'{r["model_a"][:18]}\nvs {r["model_b"][:18]}', fontsize=10)
        ax.legend(fontsize=8, loc='upper left')
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\nWrote figure: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all-pairs", action="store_true",
                   help="Run all 3 model pairs (instruct↔r1, instruct↔base, r1↔base) using "
                        "results/<model>/ for each. Overrides --model-a/--model-b.")
    p.add_argument("--model-a-dir", type=Path,
                   help="Path to model A's results dir (e.g. results/Qwen2.5-1.5B-Instruct or "
                        "results/Qwen2.5-1.5B-Instruct/diag_lastfull_sys_empty)")
    p.add_argument("--model-b-dir", type=Path,
                   help="Path to model B's results dir")
    p.add_argument("--layer-a", type=int, default=None,
                   help="Override layer for model A (otherwise read from results.json)")
    p.add_argument("--layer-b", type=int, default=None,
                   help="Override layer for model B")
    p.add_argument("--n-partitions", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", type=Path,
                   default=RESULTS_DIR / "basis_drift_null",
                   help="Directory for per-pair JSON files")
    p.add_argument("--tag", default=None,
                   help="Suffix for output file names (e.g. 'lastfull')")
    args = p.parse_args()

    ensure_dirs()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.all_pairs:
        pairs = [
            ("instruct",  "r1distill"),
            ("instruct",  "base"),
            ("r1distill", "base"),
        ]
        results = []
        for a_key, b_key in pairs:
            a_dir = RESULTS_DIR / MODEL_NAMES[a_key]
            b_dir = RESULTS_DIR / MODEL_NAMES[b_key]
            r = basis_drift_control(a_dir, b_dir,
                                    n_partitions=args.n_partitions, seed=args.seed)
            report(r)
            results.append(r)
            tag = f"_{args.tag}" if args.tag else ""
            with open(args.out_dir / f"{a_key}_vs_{b_key}{tag}.json", "w") as f:
                json.dump(r, f, indent=2)
        suffix = f"_{args.tag}" if args.tag else ""
        maybe_plot(results, args.out_dir / f"all_pairs{suffix}.png")
        return

    if args.model_a_dir is None or args.model_b_dir is None:
        raise SystemExit("Pass --all-pairs or both --model-a-dir and --model-b-dir.")

    r = basis_drift_control(args.model_a_dir, args.model_b_dir,
                            layer_a=args.layer_a, layer_b=args.layer_b,
                            n_partitions=args.n_partitions, seed=args.seed)
    report(r)

    pair_tag = f"{args.model_a_dir.name}_vs_{args.model_b_dir.name}"
    if args.tag:
        pair_tag += f"_{args.tag}"
    out_json = args.out_dir / f"{pair_tag}.json"
    with open(out_json, "w") as f:
        json.dump(r, f, indent=2)
    print(f"\nWrote {out_json}")
    maybe_plot([r], args.out_dir / f"{pair_tag}.png")


if __name__ == "__main__":
    main()
