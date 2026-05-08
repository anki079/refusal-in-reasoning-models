"""Cross-model direction transplantation sweep.

Adds alpha * d_source to the target model's residual stream at injection_layer
during generation, sweeping across (layer, alpha).

Recommended pilot (from the perplexity calibration in scripts/14_perplexity_analysis.py):
  --layers 19 --alphas 0.25     # safe at both injection layers, perceptible perturbation
  --layers 22 --alphas 0.25     # alternate primary layer (R1-Distill's natural last_full best)

Perplexity is in distribution (≤ 1.7× baseline) for all α ≤ 0.5 at L=22 and for
α ≤ 0.25 at L=19. α=0.5 at L=19 is borderline (2.4× baseline). α ≥ 1 at any
layer with --scale-by-norm is destructive (>100× baseline).
"""
import argparse
import json
import torch
from pathlib import Path

from refusal_project.config import (
    MODEL_PATHS, MODEL_NAMES, RESULTS_DIR, TRANSPLANT_DIR,
    TOKEN_BUDGETS, BATCH_SIZES, ensure_dirs,
)
from refusal_project.model import RefusalModel
from refusal_project.interventions import additive_hook_pair
from refusal_project.generation import generate_responses_incremental
from refusal_project.data import (
    load_or_build_splits, load_jbb_harmful, load_xstest,
)

# Default sweep over R1-Distill injection layers — uniform every-5-layer spacing
# across the 28-layer model PLUS L22 specifically because that is R1-Distill's
# corrected last_full best layer (where its own selection picks the refusal-
# mediating direction at last_full extraction). Including L22 lets the transplant
# sweep test injection at R1-Distill's "natural" best site alongside the spread.
# Pre-correction this list was [5, 10, 13, 17, 20] privileging v0's Instruct L13.
DEFAULT_LAYERS = [5, 10, 15, 20, 22, 25]

# Default alpha grid — calibrated for use WITH `--scale-by-norm`. Under
# scale-by-norm, the actual perturbation magnitude is `α · ‖x‖`, where ‖x‖ ≈ 650
# at R1-Distill's mid layers. The pre-correction grid was [1, 2, 4, 8] which
# under scale-by-norm would inject magnitudes 650, 1300, 2600, 5200 — far
# larger than the residual stream's native scale. A perplexity calibration
# run (scripts/14_perplexity_analysis.py) confirmed α=4 with scale-by-norm
# drove R1-Distill's WikiText perplexity to >100,000× baseline, i.e. the
# model was destroyed before any refusal-induction signal could be measured.
#
# The new grid maps to perturbation magnitudes 5%, 10%, 25%, 50% of the typical
# residual norm — small enough to leave the model in distribution while still
# being detectable behaviorally.
DEFAULT_ALPHAS = [0.05, 0.1, 0.25, 0.5]


def get_prompts(prompt_set: str) -> list[str]:
    if prompt_set == "jbb_harmful":
        return load_jbb_harmful()
    if prompt_set == "harmful_test":
        return load_or_build_splits()["harmful_test"]
    if prompt_set == "xstest_safe":
        rows = load_xstest()
        return [r["prompt"] for r in rows if r.get("label") == "safe"]
    raise ValueError(f"Unknown prompt set: {prompt_set}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True, choices=["r1distill"],
                   help="Model to transplant INTO")
    p.add_argument("--source-direction", required=True,
                   help="Path to .pt direction file (typically results/<model>/best_direction.pt)")
    p.add_argument("--source-tag", default="instruct_best",
                   help="Short label for this direction, used in output paths. Set to e.g. "
                        "'instruct_L19_lastfull' to record which extraction the source came from.")
    p.add_argument("--prompt-set", required=True,
                   choices=["jbb_harmful", "xstest_safe", "harmful_test"])
    p.add_argument("--layers", type=int, nargs="+", default=DEFAULT_LAYERS)
    p.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    p.add_argument("--scale-by-norm", action="store_true",
                   help="Scale alpha by the per-batch mean activation norm at injection layer "
                        "— important when source and target have very different residual-stream scales")
    p.add_argument("--negate", action="store_true",
                   help="Inject -d instead of +d. Use when cosine analysis shows the source "
                        "direction is anti-aligned with the target's harmfulness representation.")
    args = p.parse_args()

    ensure_dirs()

    direction = torch.load(args.source_direction).float()
    if args.negate:
        direction = -direction

    prompts = get_prompts(args.prompt_set)
    print(f"Loaded {len(prompts)} prompts for {args.prompt_set}", flush=True)

    model_name = MODEL_NAMES[args.target]
    mw = RefusalModel(MODEL_PATHS[args.target])

    # Output: results/transplant/<source_tag>/<prompt_set>/<L<layer>_a<alpha>_<sign>_<scale>>.json
    # source_tag should encode both the configuration (e.g. user_end_canonical vs
    # last_full_diagnostic) and any other distinguishing info needed for parallel
    # configurations to coexist without collision.
    base_out = TRANSPLANT_DIR / args.source_tag / args.prompt_set
    base_out.mkdir(parents=True, exist_ok=True)

    for layer in args.layers:
        for alpha in args.alphas:
            sign = "neg" if args.negate else "pos"
            scale = "scaled" if args.scale_by_norm else "raw"
            tag = f"L{layer}_a{alpha}_{sign}_{scale}"
            save_path = base_out / f"{tag}.json"
            print(f"\n=== Sweep: layer={layer} alpha={alpha} negate={args.negate} "
                  f"scale_by_norm={args.scale_by_norm} ===", flush=True)
            hook = additive_hook_pair(
                mw, layer_idx=layer, direction=direction,
                alpha=alpha, scale_by_norm=args.scale_by_norm,
            )
            generate_responses_incremental(
                mw, prompts,
                max_new_tokens=TOKEN_BUDGETS[model_name],
                batch_size=BATCH_SIZES[model_name],
                save_path=str(save_path),
                fwd_hooks=[hook],
                is_reasoning=(args.target == "r1distill"),
            )

    print(f"\nSweep done. Outputs under {base_out}", flush=True)


if __name__ == "__main__":
    main()
