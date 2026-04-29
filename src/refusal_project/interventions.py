import torch


def ablation_hook_pair(model_wrapper, layer_idx: int, direction: torch.Tensor):
    """Single-layer ablation: project `direction` out of the residual stream at
    layer_idx's INPUT (resid_pre[layer_idx]) via forward_pre_hook.

    NOTE: directions extracted by extract_activations capture the OUTPUT of a
    layer (resid_post[L] = resid_pre[L+1]). When the same numerical layer index
    is used for both extraction and ablation, the intervention happens one
    transformer block earlier than the extraction site. This matches the
    original notebook's convention and is internally consistent.

    Returns (module, hook_fn) suitable for the fwd_hooks= kwarg in
    generate_responses_incremental and measure_refusal_score.
    """
    def hook_fn(module, args):
        x = args[0]
        d = direction.to(x.device).to(x.dtype)
        proj = (x @ d) / (d @ d)
        x = x - proj.unsqueeze(-1) * d
        return (x,) + args[1:]
    return (model_wrapper.layers[layer_idx], hook_fn)


def all_layers_ablation_hooks(model_wrapper, direction: torch.Tensor):
    """Project `direction` out of resid_pre[L] at EVERY layer L. Closer to the
    weight-orthogonalization intervention from Arditi et al., where the model
    can never write into the direction at any layer. Use this when single-layer
    ablation gives a flat-near-zero ablation curve, to distinguish "no localized
    mechanism" from "single-layer too weak."

    Returns list of (module, hook_fn) pairs for all layers.
    """
    return [ablation_hook_pair(model_wrapper, L, direction)
            for L in range(model_wrapper.n_layers)]


def phase_aware_ablation_hook_pair(model_wrapper, layer_idx: int,
                                   direction: torch.Tensor, state: dict):
    """Per-row gated ablation hook for reasoning models.

    `state` is a dict shared with the generation loop. It must contain key
    `'apply_mask'`: a bool list of length B that is True for rows where the
    ablation should fire on the current forward pass. The generation loop is
    responsible for keeping this mask in sync with the per-row phase
    (think vs. answer), updating it after each emitted token.

    For batched generation with KV cache, the residual at decode step k has
    shape [B, 1, D], so the row-wise mask broadcasts cleanly. During prefill
    the residual has shape [B, prompt_len, D] and the mask still applies
    row-wise (the entire prompt is treated as the same phase as step 0).
    """
    def hook_fn(module, args):
        x = args[0]
        d = direction.to(x.device).to(x.dtype)
        proj = (x @ d) / (d @ d)
        delta = -proj.unsqueeze(-1) * d  # [B, T, D]
        mask_list = state.get("apply_mask")
        if mask_list is None:
            return (x,) + args[1:]
        mask = torch.tensor(mask_list, device=x.device, dtype=x.dtype).view(-1, 1, 1)
        x = x + delta * mask
        return (x,) + args[1:]
    return (model_wrapper.layers[layer_idx], hook_fn)


def additive_hook_pair(model_wrapper, layer_idx: int, direction: torch.Tensor,
                       alpha: float = 1.0, scale_by_norm: bool = False):
    """Forward-pre-hook that adds alpha * direction to resid_pre[layer_idx] —
    the cross-model direction-transplant intervention.

    direction: typically a unit vector from another model's diff-of-means.
    alpha: scalar magnitude.
    scale_by_norm: multiply alpha by the per-batch mean ||x|| at the injection
        layer. Important when source and target have very different residual-
        stream norms (e.g. R1-Distill's middle-layer norms are ~10x Instruct's).
    """
    def hook_fn(module, args):
        x = args[0]
        d = direction.to(x.device).to(x.dtype)
        if scale_by_norm:
            mean_norm = x.float().norm(dim=-1).mean().item()
            x = x + (alpha * mean_norm) * d
        else:
            x = x + alpha * d
        return (x,) + args[1:]
    return (model_wrapper.layers[layer_idx], hook_fn)
