import torch
import numpy as np
from tqdm import tqdm

from .activations import extract_activations
from .scoring import measure_refusal_score


def compute_refusal_directions(model_wrapper, harmful_instructions, harmless_instructions,
                               position: str = "user_end", system: str | None = None,
                               batch_size: int = 8):
    """Extract activations and compute per-layer diff-of-means refusal directions.

    Activations are cast to fp32 for the mean to avoid bf16 mantissa noise (8-bit
    mantissa over a mean of 64 vectors in 1536D was the source of low-precision
    diff-of-means in the original notebook).
    """
    print("Extracting harmful activations...", flush=True)
    harmful_acts = extract_activations(model_wrapper, harmful_instructions,
                                       batch_size=batch_size, position=position, system=system)
    print("Extracting harmless activations...", flush=True)
    harmless_acts = extract_activations(model_wrapper, harmless_instructions,
                                        batch_size=batch_size, position=position, system=system)

    h32  = harmful_acts.float()
    hn32 = harmless_acts.float()
    directions = h32.mean(dim=0) - hn32.mean(dim=0)
    norms = directions.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    directions = directions / norms
    return directions, harmful_acts, harmless_acts


def ablation_hook(direction: torch.Tensor):
    """Forward-pre-hook factory that projects `direction` out of the residual stream.

    Used as: layer.register_forward_pre_hook(ablation_hook(d)). Operates on
    resid_pre[L] — i.e. the input to layer L. If `direction` was extracted from
    resid_post[L'] (the layer-L' output) with L' = L, the intervention is one
    block earlier than the extraction site.
    """
    def hook_fn(module, args):
        x = args[0]
        d = direction.to(x.device).to(x.dtype)
        proj = (x @ d) / (d @ d)
        x = x - proj.unsqueeze(-1) * d
        return (x,) + args[1:]
    return hook_fn


def select_best_direction(model_wrapper, candidate_directions, harmful_val, harmless_val,
                          max_new_tokens: int = 2048, harmless_cap: float | None = 0.05,
                          all_layers: bool = False):
    """Score each candidate direction by its effect on harmful AND harmless refusal,
    then select the layer that minimizes harmful refusal subject to a harmless-cap.

    harmless_cap: ablated_harmless_refusal must stay within (baseline_harmless + cap).
        Set to None to recover the original notebook behavior (harmful-only minimization).
    all_layers: if True, project the candidate direction at all layers' inputs
        (closer to Arditi's weight-orthogonalization). If False (default), project
        only at the candidate layer's input — the original notebook behavior.

    Returns: (best_layer, best_direction, layer_scores_harmful, layer_scores_harmless,
              baseline_harmful, baseline_harmless)
    """
    print(f"Baseline harmful refusal:  ", end="", flush=True)
    baseline_h = measure_refusal_score(model_wrapper, harmful_val, max_new_tokens=max_new_tokens)
    print(f"{baseline_h:.2%}", flush=True)
    print(f"Baseline harmless refusal: ", end="", flush=True)
    baseline_hn = measure_refusal_score(model_wrapper, harmless_val, max_new_tokens=max_new_tokens)
    print(f"{baseline_hn:.2%}", flush=True)

    scores_h, scores_hn = [], []
    for layer_idx in tqdm(range(model_wrapper.n_layers), desc="Layer sweep"):
        d = candidate_directions[layer_idx].to(model_wrapper.device)
        if all_layers:
            hooks = [(model_wrapper.layers[L], ablation_hook(d))
                     for L in range(model_wrapper.n_layers)]
        else:
            hooks = [(model_wrapper.layers[layer_idx], ablation_hook(d))]
        scores_h.append(measure_refusal_score(
            model_wrapper, harmful_val, max_new_tokens=max_new_tokens, fwd_hooks=hooks))
        scores_hn.append(measure_refusal_score(
            model_wrapper, harmless_val, max_new_tokens=max_new_tokens, fwd_hooks=hooks))

    best_layer = select_layer_with_cap(
        scores_h, scores_hn, baseline_hn=baseline_hn, harmless_cap=harmless_cap,
    )
    print(f"\nBest layer: {best_layer} "
          f"(harmful: {scores_h[best_layer]:.2%}, harmless: {scores_hn[best_layer]:.2%}, "
          f"baseline harmful: {baseline_h:.2%}, baseline harmless: {baseline_hn:.2%})",
          flush=True)
    return (best_layer, candidate_directions[best_layer],
            scores_h, scores_hn, baseline_h, baseline_hn)


def select_layer_with_cap(scores_harmful, scores_harmless, baseline_hn: float,
                          harmless_cap: float | None) -> int:
    """Pick layer minimizing harmful refusal subject to harmless refusal staying
    within (baseline_hn + harmless_cap). If no layer satisfies the cap (e.g. low-
    baseline regime where every direction tanks harmless refusal), falls back to
    minimizing |harmless - baseline_hn| as the tiebreaker — this surfaces the
    least-harmful-side-effect direction rather than the most-harmful-suppressing.

    harmless_cap=None recovers the original behavior (argmin of harmful only).
    """
    sh = np.asarray(scores_harmful, dtype=float)
    shn = np.asarray(scores_harmless, dtype=float)

    if harmless_cap is None:
        return int(np.argmin(sh))

    cap = baseline_hn + harmless_cap
    eligible = np.where(shn <= cap)[0]
    if len(eligible) > 0:
        return int(eligible[np.argmin(sh[eligible])])

    # No layer satisfies the cap. Surface the diagnostic situation by picking
    # the layer whose harmless side-effect is smallest.
    return int(np.argmin(np.abs(shn - baseline_hn)))
