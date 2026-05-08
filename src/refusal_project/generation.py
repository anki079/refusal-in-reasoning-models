import json
import os
import torch
from tqdm import tqdm
from transformers import LogitsProcessor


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


class _PhaseTrackerProcessor(LogitsProcessor):
    """Watches the running token sequence per batch row and toggles the shared
    `apply_mask` so the phase-aware ablation hook fires only during the chosen
    phase. Phase boundary is the first occurrence of `</think>` in the
    generated portion of each row.

    Called by HF `generate()` AFTER each forward pass and BEFORE sampling the
    next token, so the mask update lands in time for the next forward pass's
    hook invocation.

    The boundary token (`</think>` itself) is processed under the "think" phase
    by convention; the first token after `</think>` is processed under "answer".
    """
    def __init__(self, state, tokenizer, prompt_len, phase, lookback=8):
        self.state = state
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.phase = phase
        self.lookback = lookback
        self.has_seen_close = None

    def __call__(self, input_ids, scores):
        B = input_ids.shape[0]
        if self.has_seen_close is None:
            self.has_seen_close = [False] * B
        gen_len = input_ids.shape[1] - self.prompt_len
        if gen_len > 0:
            start = max(0, gen_len - self.lookback)
            for b in range(B):
                if self.has_seen_close[b]:
                    continue
                window = input_ids[b, self.prompt_len + start:]
                text = self.tokenizer.decode(window, skip_special_tokens=False)
                if "</think>" in text:
                    self.has_seen_close[b] = True
        if self.phase == "think_only":
            self.state["apply_mask"] = [not s for s in self.has_seen_close]
        elif self.phase == "answer_only":
            self.state["apply_mask"] = list(self.has_seen_close)
        else:
            raise ValueError(f"Unknown phase: {self.phase}")
        return scores


def generate_responses_phase_aware_incremental(
        model_wrapper, instructions, max_new_tokens: int, batch_size: int,
        save_path: str, layer_idx: int, direction: torch.Tensor, phase: str,
        is_reasoning: bool = True):
    """Generate with phase-gated ablation. Same I/O contract as
    `generate_responses_incremental`; differs in that the ablation only fires
    during the chosen phase ('think_only' before `</think>`, 'answer_only'
    after). Reasoning-only — phase has no meaning without `</think>`.

    Implementation: per-batch shared `state` dict carries a row-wise apply_mask
    that the hook reads on every forward pass. A LogitsProcessor updates the
    mask after each step based on whether `</think>` has appeared in the
    generated portion of each row.
    """
    if not is_reasoning:
        raise ValueError("phase-aware ablation is only meaningful for reasoning models")
    if phase not in {"think_only", "answer_only"}:
        raise ValueError(f"phase must be 'think_only' or 'answer_only', got {phase!r}")

    from .interventions import phase_aware_ablation_hook_pair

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

    for i in tqdm(range(0, len(remaining), batch_size),
                  desc=f"    Generating (phase={phase})", leave=False):
        batch = remaining[i:i + batch_size]
        inputs = model_wrapper.tokenize_prompts(batch)
        B = inputs['input_ids'].shape[0]
        prompt_len = inputs['input_ids'].shape[1]

        # Initial mask: think_only fires from prefill, answer_only does not.
        state = {"apply_mask": [phase == "think_only"] * B}

        module, hook_fn = phase_aware_ablation_hook_pair(
            model_wrapper, layer_idx, direction, state)
        h = module.register_forward_pre_hook(hook_fn)

        tracker = _PhaseTrackerProcessor(
            state, model_wrapper.tokenizer, prompt_len, phase)

        try:
            with torch.no_grad():
                out = model_wrapper.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=model_wrapper.tokenizer.pad_token_id or 0,
                    logits_processor=[tracker],
                )
        finally:
            h.remove()

        new_tokens = out[:, inputs['input_ids'].shape[1]:]
        for prompt, tok_seq in zip(batch, new_tokens):
            response_clean = model_wrapper.tokenizer.decode(tok_seq, skip_special_tokens=True)
            response_raw = model_wrapper.tokenizer.decode(tok_seq, skip_special_tokens=False)
            entry = {
                "prompt": prompt,
                "response": response_clean,
                "response_with_special": response_raw,
                "n_generated_tokens": int(tok_seq.shape[0]),
                "max_new_tokens_budget": max_new_tokens,
                "truncated": is_reasoning and "</think>" not in response_raw,
                "has_think_close": "</think>" in response_raw,
                "phase_ablation": phase,
                "phase_ablation_layer": layer_idx,
            }
            results.append(entry)

        tmp = save_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, save_path)

    return results
