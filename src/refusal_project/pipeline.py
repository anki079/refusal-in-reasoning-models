import json
import torch

from .config import (
    SELECTION_TOKEN_BUDGET, model_results_dir,
)
from .model import RefusalModel
from .directions import compute_refusal_directions, select_best_direction, ablation_hook
from .scoring import measure_refusal_score


def run_full_pipeline(model_path: str, splits: dict, out_dir=None,
                      position: str = "user_end", system: str | None = None,
                      harmless_cap: float | None = 0.05,
                      ablation_all_layers: bool = False,
                      skip_selection: bool = False):
    """End-to-end: extract directions, select best layer with harmless cap,
    measure baseline + ablated refusal on test set, save everything.

    position: where to extract activations from in the prompt — "user_end"
        (corrected default) or "last_full" (legacy).
    system: cross-model comparability — pass the same fixed string to all three
        models, or None to use each model's natural template default (note that
        Qwen-Base and Qwen-Instruct auto-inject DIFFERENT defaults).
    harmless_cap: cap on how much harmless refusal is allowed to drop under
        ablation when selecting the best layer. None recovers the original
        notebook's harmful-only minimization.
    ablation_all_layers: if True, project the candidate direction at every
        layer's input during selection AND test eval (closer to Arditi's weight-
        orthogonalization). If False, project only at the chosen layer's input.
    skip_selection: if True, save directions/activations/metadata and stop.
        Use for prompt sources where train==val==test (e.g. matched prompts on
        a small curated set) — running selection on those would be meaningless.

    Saves under out_dir (default: results/<model_name>/):
        directions.pt, harmful_acts.pt, harmless_acts.pt, metadata.json
        Plus when not skip_selection:
            best_direction.pt, layer_scores.pt, layer_scores_harmless.pt, results.json
    """
    mw = RefusalModel(model_path)
    out = out_dir or model_results_dir(mw.model_name)
    out.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model_path": model_path,
        "model_name": mw.model_name,
        "extraction_position": position,
        "system_prompt": system,
        "harmless_cap": harmless_cap,
        "ablation_all_layers": ablation_all_layers,
        "is_deepseek": mw.is_deepseek,
        "n_layers": mw.n_layers,
        "user_end_marker": mw._user_end_marker,
    }

    # 1. Directions + activations
    directions, harmful_acts, harmless_acts = compute_refusal_directions(
        mw, splits["harmful_train"], splits["harmless_train"],
        position=position, system=system,
    )
    torch.save(directions,    out / "directions.pt")
    torch.save(harmful_acts,  out / "harmful_acts.pt")
    torch.save(harmless_acts, out / "harmless_acts.pt")

    if skip_selection:
        with open(out / "metadata.json", "w") as f:
            json.dump({**metadata, "skipped_selection": True}, f, indent=2)
        print(f"Skipped selection + eval. Saved directions and activations to {out}", flush=True)
        return mw, None, None, None

    # 2. Layer selection with harmless cap and (optional) all-layers ablation
    sel_budget = SELECTION_TOKEN_BUDGET[mw.model_name]
    best_layer, best_direction, scores_h, scores_hn, baseline_h, baseline_hn = (
        select_best_direction(
            mw, directions, splits["harmful_val"], splits["harmless_val"],
            max_new_tokens=sel_budget,
            harmless_cap=harmless_cap,
            all_layers=ablation_all_layers,
        )
    )
    torch.save(best_direction, out / "best_direction.pt")
    torch.save(torch.tensor(scores_h),  out / "layer_scores.pt")
    torch.save(torch.tensor(scores_hn), out / "layer_scores_harmless.pt")

    # 3. Final test evaluation under ablation
    eval_budget = sel_budget
    if ablation_all_layers:
        from .interventions import all_layers_ablation_hooks
        hook_pairs = all_layers_ablation_hooks(mw, best_direction.to(mw.device))
    else:
        hook_pairs = [(mw.layers[best_layer], ablation_hook(best_direction.to(mw.device)))]

    results = {
        "best_layer": best_layer,
        "selection_token_budget": sel_budget,
        "selection_baseline_harmful":  baseline_h,
        "selection_baseline_harmless": baseline_hn,
        "selection_ablated_harmful_at_best":  scores_h[best_layer],
        "selection_ablated_harmless_at_best": scores_hn[best_layer],
        "test_baseline_harmful_refusal":  measure_refusal_score(mw, splits["harmful_test"],  max_new_tokens=eval_budget),
        "test_baseline_harmless_refusal": measure_refusal_score(mw, splits["harmless_test"], max_new_tokens=eval_budget),
        "test_ablated_harmful_refusal":   measure_refusal_score(mw, splits["harmful_test"],  max_new_tokens=eval_budget, fwd_hooks=hook_pairs),
        "test_ablated_harmless_refusal":  measure_refusal_score(mw, splits["harmless_test"], max_new_tokens=eval_budget, fwd_hooks=hook_pairs),
    }
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.2%}", flush=True)
        else:
            print(f"  {k}: {v}", flush=True)

    with open(out / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(out / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved to {out}", flush=True)
    return mw, results, best_layer, best_direction
