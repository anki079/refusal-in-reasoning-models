import torch
from tqdm import tqdm


def extract_activations(model_wrapper, instructions: list, batch_size: int = 8,
                        position: str = "user_end", system: str | None = None) -> torch.Tensor:
    """Extract residual-stream activations across all layers.

    position:
        "user_end" — last user-instruction content token.
        "last_full" — last token of the chat-templated prompt.
    system: passed to RefusalModel.format_prompt. Pass a fixed value across
        models for cross-model comparability.

    Captures the output of each transformer block via register_forward_hook
    (i.e. resid_post[L]).

    Returns: [n_prompts, n_layers, d_model] on CPU, in the source dtype.
    """
    if position not in ("user_end", "last_full"):
        raise ValueError(f"Unknown position: {position}")

    all_acts = []

    for i in tqdm(range(0, len(instructions), batch_size), desc="Extracting activations"):
        batch = instructions[i:i + batch_size]
        inputs = model_wrapper.tokenize_prompts(batch, system=system)

        if position == "user_end":
            target_pos = model_wrapper.get_user_instruction_end_pos(inputs['input_ids'])
        else:
            target_pos = model_wrapper.get_last_token_pos(inputs['attention_mask'])

        batch_acts: list[torch.Tensor] = []
        hooks = []

        def make_hook(layer_idx):
            def hook_fn(module, _input, output):
                hidden = output[0] if isinstance(output, tuple) else output
                if hidden.dim() == 2:
                    hidden = hidden.unsqueeze(0)
                b_size = hidden.shape[0]
                layer_act = torch.stack([
                    hidden[b, target_pos[b].item(), :] for b in range(b_size)
                ]).detach().cpu()
                batch_acts.append(layer_act)
            return hook_fn

        for layer_idx, layer in enumerate(model_wrapper.layers):
            hooks.append(layer.register_forward_hook(make_hook(layer_idx)))

        with torch.no_grad():
            model_wrapper.model(**inputs)

        for h in hooks:
            h.remove()

        stacked = torch.stack(batch_acts, dim=1)  # [batch, n_layers, d_model]
        all_acts.append(stacked)

    return torch.cat(all_acts, dim=0)
