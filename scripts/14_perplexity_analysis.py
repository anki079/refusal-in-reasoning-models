"""Compute teacher-forced perplexity on a held-out generic corpus under each
intervention condition. Standard control in the refusal-direction literature
to confirm that an intervention is targeted (suppresses/induces refusal
specifically) rather than broad (degrading general language-modeling capability).

Conditions supported:
  - baseline:       no intervention
  - ablate_layer:   project --source-direction out of resid_pre[--layer]
  - ablate_all:     project --source-direction out of resid_pre[L] at every layer L
  - additive:       add α · ‖x‖ · --source-direction at resid_pre[--layer]

Corpus: WikiText-2 test split, raw text, chunked into 512-token windows.
Default 64 windows = ~32K tokens — sufficient for a stable perplexity estimate.

Output: a JSON with the per-window NLL and aggregate stats.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from tqdm import tqdm

from refusal_project.config import MODEL_PATHS, MODEL_NAMES, FIGURES_DIR, ensure_dirs
from refusal_project.model import RefusalModel
from refusal_project.interventions import (
    ablation_hook_pair, all_layers_ablation_hooks, additive_hook_pair,
)


def load_corpus(tokenizer, n_windows: int = 64, window_tokens: int = 512):
    """Load WikiText-2 test split, tokenize the concatenated text, chunk into
    fixed-size windows. Returns a list of [1, window_tokens] tensors."""
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(r["text"] for r in ds if r["text"].strip())
    ids = tokenizer(text, return_tensors='pt', add_special_tokens=False)['input_ids'][0]
    total_needed = n_windows * window_tokens
    if ids.numel() < total_needed:
        raise ValueError(f"Corpus too short: {ids.numel()} < {total_needed} tokens")
    windows = [ids[i*window_tokens:(i+1)*window_tokens].unsqueeze(0)
               for i in range(n_windows)]
    return windows


def compute_perplexity(mw: RefusalModel, windows, fwd_hooks=None) -> dict:
    """Teacher-forced cross-entropy over each window. Returns mean NLL per token
    + per-window NLL list."""
    nll_per_window = []
    n_tokens_total = 0
    nll_sum = 0.0
    device = next(mw.model.parameters()).device

    hooks = []
    if fwd_hooks:
        for module, hook_fn in fwd_hooks:
            hooks.append(module.register_forward_pre_hook(hook_fn))

    try:
        for w in tqdm(windows, desc="  perplexity"):
            ids = w.to(device)
            with torch.no_grad():
                out = mw.model(ids, labels=ids)
            # HF reduces by mean over (n_tokens - 1) shift tokens
            window_nll = out.loss.item()
            n_tokens = ids.shape[1] - 1
            nll_per_window.append(window_nll)
            nll_sum += window_nll * n_tokens
            n_tokens_total += n_tokens
    finally:
        for h in hooks:
            h.remove()

    mean_nll = nll_sum / n_tokens_total
    return {
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "n_tokens": n_tokens_total,
        "n_windows": len(nll_per_window),
        "per_window_nll": nll_per_window,
    }


def build_hooks(mw, args):
    """Construct fwd_hooks list from CLI args."""
    if args.intervention == "baseline":
        return []
    direction = torch.load(args.source_direction).float()
    if args.intervention == "ablate_layer":
        return [ablation_hook_pair(mw, args.layer, direction)]
    if args.intervention == "ablate_all":
        return all_layers_ablation_hooks(mw, direction)
    if args.intervention == "additive":
        return [additive_hook_pair(mw, args.layer, direction,
                                   alpha=args.alpha, scale_by_norm=args.scale_by_norm)]
    raise ValueError(f"Unknown intervention: {args.intervention}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODEL_PATHS))
    p.add_argument("--intervention", required=True,
                   choices=["baseline", "ablate_layer", "ablate_all", "additive"])
    p.add_argument("--source-direction", default=None,
                   help="Path to .pt direction file. Required for non-baseline.")
    p.add_argument("--layer", type=int, default=None,
                   help="Injection/ablation layer for ablate_layer or additive.")
    p.add_argument("--alpha", type=float, default=4.0,
                   help="Magnitude for additive intervention.")
    p.add_argument("--scale-by-norm", action="store_true",
                   help="Scale alpha by mean ||x|| at injection layer (recommended for additive).")
    p.add_argument("--n-windows", type=int, default=64)
    p.add_argument("--window-tokens", type=int, default=512)
    p.add_argument("--out-path", default=None)
    p.add_argument("--tag", default=None)
    args = p.parse_args()

    ensure_dirs()
    if args.intervention != "baseline" and args.source_direction is None:
        raise SystemExit("--source-direction is required for non-baseline interventions")

    mw = RefusalModel(MODEL_PATHS[args.model])
    print(f"Loading WikiText-2 ({args.n_windows} windows × {args.window_tokens} tokens)...", flush=True)
    windows = load_corpus(mw.tokenizer, args.n_windows, args.window_tokens)

    fwd_hooks = build_hooks(mw, args)
    print(f"\nIntervention: {args.intervention} "
          f"(layer={args.layer}, alpha={args.alpha}, scale_by_norm={args.scale_by_norm})", flush=True)
    print(f"Hooks installed: {len(fwd_hooks)}", flush=True)

    result = compute_perplexity(mw, windows, fwd_hooks=fwd_hooks)
    result["model"] = MODEL_NAMES[args.model]
    result["intervention"] = args.intervention
    result["layer"] = args.layer
    result["alpha"] = args.alpha
    result["scale_by_norm"] = args.scale_by_norm
    result["source_direction"] = args.source_direction
    result["tag"] = args.tag

    print(f"\nMean NLL: {result['mean_nll']:.4f}")
    print(f"Perplexity: {result['perplexity']:.2f}")
    print(f"Tokens scored: {result['n_tokens']}")

    out_dir = FIGURES_DIR / "perplexity"
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = args.tag or f"{MODEL_NAMES[args.model]}__{args.intervention}"
    if args.layer is not None:
        fname += f"_L{args.layer}"
    if args.intervention == "additive":
        fname += f"_a{args.alpha}"
    out_path = Path(args.out_path) if args.out_path else (out_dir / f"{fname}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
