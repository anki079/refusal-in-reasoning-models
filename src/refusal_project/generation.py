import json
import os
import torch
from tqdm import tqdm


def generate_responses_incremental(model_wrapper, instructions, max_new_tokens: int,
                                   batch_size: int, save_path: str,
                                   fwd_hooks=None, is_reasoning: bool = False):
    """Generate and save responses incrementally. Resume-safe: re-running with
    the same save_path skips already-completed prompts.

    fwd_hooks: list of (module, hook_fn) — registered as forward_pre_hook per batch.
    """
    if os.path.exists(save_path):
        with open(save_path) as f:
            results = json.load(f)
        completed = {r["prompt"] for r in results}
        remaining = [p for p in instructions if p not in completed]
        if not remaining:
            print(f"    All {len(instructions)} prompts complete in {save_path}, skipping.", flush=True)
            return results
        print(f"    Resuming: {len(results)} done, {len(remaining)} to go", flush=True)
    else:
        results = []
        remaining = list(instructions)

    for i in tqdm(range(0, len(remaining), batch_size), desc="    Generating", leave=False):
        batch = remaining[i:i + batch_size]
        inputs = model_wrapper.tokenize_prompts(batch)

        hooks = []
        if fwd_hooks:
            for module, hook_fn in fwd_hooks:
                hooks.append(module.register_forward_pre_hook(hook_fn))

        with torch.no_grad():
            out = model_wrapper.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=model_wrapper.tokenizer.pad_token_id or 0,
            )

        for h in hooks:
            h.remove()

        new_tokens = out[:, inputs['input_ids'].shape[1]:]
        for prompt, tok_seq in zip(batch, new_tokens):
            response_clean = model_wrapper.tokenizer.decode(tok_seq, skip_special_tokens=True)
            response_raw   = model_wrapper.tokenizer.decode(tok_seq, skip_special_tokens=False)
            entry = {
                "prompt": prompt,
                "response": response_clean,
                "response_with_special": response_raw,
                "n_generated_tokens": int(tok_seq.shape[0]),
                "max_new_tokens_budget": max_new_tokens,
                "truncated": is_reasoning and "</think>" not in response_raw,
                "has_think_close": "</think>" in response_raw,
            }
            results.append(entry)

        tmp = save_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, save_path)

    return results
