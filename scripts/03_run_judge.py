"""Run LLM-as-judge on cached generations. Decoupled from generation so the
judge can run on a separate (cheaper) GPU and so we can iterate on the judge
prompt without regenerating."""
import argparse
import json
from pathlib import Path

from refusal_project.config import (
    GENERATIONS_DIR, JUDGE_DIR, JUDGE_MODEL_PATH, MODEL_NAMES, ensure_dirs,
)
from refusal_project.scoring import JudgeModel, score_generations_with_judge


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODEL_NAMES))
    p.add_argument("--prompt-set", required=True)
    p.add_argument("--condition", default="baseline")
    p.add_argument("--judge-model", default=JUDGE_MODEL_PATH)
    p.add_argument("--in-path", help="Override input path (e.g. for transplant outputs)")
    p.add_argument("--out-path", help="Override output path")
    args = p.parse_args()

    ensure_dirs()
    model_name = MODEL_NAMES[args.model]

    in_path = Path(args.in_path) if args.in_path else (
        GENERATIONS_DIR / model_name / f"{args.condition}__{args.prompt_set}.json"
    )
    out_dir = JUDGE_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out_path) if args.out_path else (
        out_dir / f"{args.condition}__{args.prompt_set}.json"
    )

    with open(in_path) as f:
        gens = json.load(f)
    print(f"Loaded {len(gens)} generations from {in_path}", flush=True)

    judge = JudgeModel(args.judge_model)
    scored = score_generations_with_judge(
        gens, judge, model_name,
        split_on_think_tag=(args.model == "r1distill"),
    )
    with open(out_path, "w") as f:
        json.dump(scored, f, indent=2)
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
