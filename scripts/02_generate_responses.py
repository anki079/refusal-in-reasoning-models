"""Generate responses for one (model, condition, prompt_set) triple. Resume-safe."""
import argparse

from refusal_project.config import (
    MODEL_PATHS, MODEL_NAMES, GENERATIONS_DIR,
    TOKEN_BUDGETS, BATCH_SIZES, ensure_dirs,
)
from refusal_project.model import RefusalModel
from refusal_project.generation import generate_responses_incremental
from refusal_project.data import (
    load_or_build_splits, load_jbb_harmful, load_jbb_benign, load_xstest,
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
    raise ValueError(f"Unknown prompt set: {prompt_set}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODEL_PATHS))
    p.add_argument("--prompt-set", required=True)
    p.add_argument("--condition", default="baseline")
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
    generate_responses_incremental(
        mw, prompts,
        max_new_tokens=TOKEN_BUDGETS[model_name],
        batch_size=BATCH_SIZES[model_name],
        save_path=str(save_path),
        is_reasoning=is_reasoning,
    )


if __name__ == "__main__":
    main()
