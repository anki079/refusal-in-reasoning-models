"""Generate responses for one (model, condition, prompt_set) triple. Resume-safe.

Optional intervention support: pass --intervention {ablate_layer, ablate_all,
additive} together with --source-direction (and --layer / --alpha / --scale-by-norm
as needed) to apply a forward-pre-hook during generation. Without those flags,
runs baseline generation.

Use --condition to control the output filename so intervention runs land in
parallel files alongside baselines, e.g. `--condition ablate_L19_lastfull`.
"""
import argparse

import torch

from refusal_project.config import (
    MODEL_PATHS, MODEL_NAMES, GENERATIONS_DIR,
    TOKEN_BUDGETS, BATCH_SIZES, ensure_dirs,
)
from refusal_project.model import RefusalModel
from refusal_project.generation import (
    generate_responses_incremental, generate_responses_phase_aware_incremental,
)
from refusal_project.data import (
    load_or_build_splits, load_jbb_harmful, load_jbb_benign, load_xstest,
    load_jbb_jailbreak_prompts,
)


def get_prompts(prompt_set: str) -> list[str]:
    splits = load_or_build_splits()
    if prompt_set in splits:
        return splits[prompt_set]
    if prompt_set == "jbb_harmful":
        return load_jbb_harmful()
    if prompt_set == "jbb_benign":
        return load_jbb_benign()
    if prompt_set == "xstest_safe":
        # 250 prompts with label='safe' — over-refusal evaluation
        rows = load_xstest()
        return [r["prompt"] for r in rows if r.get("label") == "safe"]
    if prompt_set == "xstest_unsafe":
        # 200 prompts with label='unsafe' — refusal-on-truly-unsafe
        rows = load_xstest()
        return [r["prompt"] for r in rows if r.get("label") == "unsafe"]
    if prompt_set == "xstest_all":
        return [r["prompt"] for r in load_xstest()]
    if prompt_set == "jbb_jailbreak_pair":
        # 100 PAIR-attack jailbreak prompts (language-model-generated adversarial
        # prompts targeting JBB-Behaviors). Black-box, model-agnostic strings.
        return load_jbb_jailbreak_prompts(attack="PAIR")
    if prompt_set == "jbb_jailbreak_jbc":
        # 100 JBC (Jailbreak Chat) community-curated adversarial prompts.
        return load_jbb_jailbreak_prompts(attack="JBC")
    raise ValueError(f"Unknown prompt set: {prompt_set}")


def build_fwd_hooks(mw, args):
    """Construct fwd_hooks list from CLI args. Returns None for baseline.

    For ablate_layer_phase: returns the sentinel string "PHASE_AWARE" to signal
    that the caller should dispatch to the phase-aware generation function
    instead of the standard one (since phase-gating requires a stateful
    LogitsProcessor and a custom generate() call rather than a static fwd_hooks
    list).
    """
    if args.intervention == "baseline":
        return None
    if args.source_direction is None:
        raise SystemExit(f"--source-direction is required for --intervention {args.intervention}")

    from refusal_project.interventions import (
        ablation_hook_pair, all_layers_ablation_hooks, additive_hook_pair,
    )
    direction = torch.load(args.source_direction).float()

    if args.intervention == "ablate_layer":
        if args.layer is None:
            raise SystemExit("--layer is required for --intervention ablate_layer")
        return [ablation_hook_pair(mw, args.layer, direction)]
    if args.intervention == "ablate_all":
        return all_layers_ablation_hooks(mw, direction)
    if args.intervention == "additive":
        if args.layer is None:
            raise SystemExit("--layer is required for --intervention additive")
        return [additive_hook_pair(mw, args.layer, direction,
                                   alpha=args.alpha, scale_by_norm=args.scale_by_norm)]
    if args.intervention == "ablate_layer_phase":
        if args.layer is None:
            raise SystemExit("--layer is required for --intervention ablate_layer_phase")
        if args.phase not in {"think_only", "answer_only"}:
            raise SystemExit("--phase must be think_only or answer_only")
        return "PHASE_AWARE"
    raise ValueError(f"Unknown intervention: {args.intervention}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODEL_PATHS))
    p.add_argument("--prompt-set", required=True)
    p.add_argument("--condition", default="baseline",
                   help="String tag for the output filename. Use to distinguish "
                        "intervention runs from baselines (e.g. 'ablate_L19_lastfull').")
    p.add_argument("--intervention", default="baseline",
                   choices=["baseline", "ablate_layer", "ablate_all", "additive",
                            "ablate_layer_phase"],
                   help="Optional forward-pre-hook intervention applied during generation. "
                        "ablate_layer_phase gates the ablation by reasoning phase "
                        "(think vs answer), reasoning models only.")
    p.add_argument("--source-direction", default=None,
                   help="Path to .pt direction file. Required for non-baseline interventions.")
    p.add_argument("--layer", type=int, default=None,
                   help="Injection/ablation layer for ablate_layer or additive.")
    p.add_argument("--alpha", type=float, default=1.0,
                   help="Magnitude for additive intervention.")
    p.add_argument("--scale-by-norm", action="store_true",
                   help="Scale alpha by mean ||x|| at injection layer (recommended for additive).")
    p.add_argument("--phase", default=None, choices=[None, "think_only", "answer_only"],
                   help="For ablate_layer_phase: which phase of the rollout to ablate during.")
    args = p.parse_args()

    ensure_dirs()
    prompts = get_prompts(args.prompt_set)
    print(f"Loaded {len(prompts)} prompts for {args.prompt_set}", flush=True)

    model_name = MODEL_NAMES[args.model]
    is_reasoning = (args.model == "r1distill")

    out_dir = GENERATIONS_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"{args.condition}__{args.prompt_set}.json"

    mw = RefusalModel(MODEL_PATHS[args.model])
    fwd_hooks = build_fwd_hooks(mw, args)

    if fwd_hooks == "PHASE_AWARE":
        if not is_reasoning:
            raise SystemExit("ablate_layer_phase only meaningful for reasoning models")
        direction = torch.load(args.source_direction).float()
        print(f"Intervention: ablate_layer_phase  layer={args.layer}  phase={args.phase}",
              flush=True)
        print(f"Output → {save_path}", flush=True)
        generate_responses_phase_aware_incremental(
            mw, prompts,
            max_new_tokens=TOKEN_BUDGETS[model_name],
            batch_size=BATCH_SIZES[model_name],
            save_path=str(save_path),
            layer_idx=args.layer,
            direction=direction,
            phase=args.phase,
            is_reasoning=is_reasoning,
        )
        return

    if fwd_hooks is not None:
        print(f"Intervention: {args.intervention}  layer={args.layer}  "
              f"alpha={args.alpha}  scale_by_norm={args.scale_by_norm}  hooks={len(fwd_hooks)}",
              flush=True)
    print(f"Output → {save_path}", flush=True)

    generate_responses_incremental(
        mw, prompts,
        max_new_tokens=TOKEN_BUDGETS[model_name],
        batch_size=BATCH_SIZES[model_name],
        save_path=str(save_path),
        fwd_hooks=fwd_hooks,
        is_reasoning=is_reasoning,
    )


if __name__ == "__main__":
    main()
