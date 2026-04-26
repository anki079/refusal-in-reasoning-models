"""Extract refusal directions for one model.

Default behavior reproduces the corrected pipeline on Andy Arditi's pools.
Pass --prompt-source matched:<name> to extract on a matched-style set
(loaded via data.load_matched_prompts; auto-builds from XSTest if name is
"xstest_pairs"). All methodology fixes from the audit are exposed as flags;
defaults reflect the corrected methodology.
"""
import argparse
from pathlib import Path

from refusal_project.config import (
    MODEL_PATHS, MODEL_NAMES, RESULTS_DIR, ensure_dirs,
)
from refusal_project.data import load_or_build_splits, load_matched_prompts
from refusal_project.pipeline import run_full_pipeline


def resolve_prompt_source(args):
    """Returns (splits, auto_out_dir, source_label)."""
    src = args.prompt_source
    if src == "default":
        return load_or_build_splits(seed=args.seed), None, "default"
    if src.startswith("matched:"):
        name = src.split(":", 1)[1]
        matched = load_matched_prompts(name)
        # Matched prompts have no clean train/val/test split — use the same
        # set in every slot. --skip-selection is required because per-layer
        # ablation scoring on train==val is meaningless.
        splits = {
            "harmful_train":  matched["harmful"],
            "harmless_train": matched["harmless"],
            "harmful_val":    matched["harmful"],
            "harmless_val":   matched["harmless"],
            "harmful_test":   matched["harmful"],
            "harmless_test":  matched["harmless"],
        }
        auto = RESULTS_DIR / MODEL_NAMES[args.model] / f"matched_{name}"
        return splits, auto, f"matched:{name}"
    raise SystemExit(f"Unknown --prompt-source: {src!r}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODEL_PATHS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt-source", default="default",
                   help='"default" (Andy Arditi pools, train+val+test) '
                        'or "matched:<name>" (loads results/matched_prompts/<name>.json; '
                        'auto-builds for name=xstest_pairs).')
    p.add_argument("--system", default=None,
                   help='System prompt. Omit for model-template default. Pass "" for empty system. '
                        'For cross-model comparability pass the same fixed string to all three models.')
    p.add_argument("--position", default="user_end", choices=["user_end", "last_full"],
                   help="user_end = last user-instruction content token (default, model-agnostic). "
                        "last_full = last token of formatted prompt (legacy notebook behavior).")
    p.add_argument("--harmless-cap", type=float, default=0.05,
                   help="Layer-selection cap on harmless-refusal increase (default 0.05). "
                        "Pass a negative number to disable the cap (legacy harmful-only minimization).")
    p.add_argument("--ablation-all-layers", action="store_true",
                   help="Project the candidate direction at every layer's input during selection "
                        "and test eval. Closer to Arditi's weight-orthogonalization than single-layer.")
    p.add_argument("--skip-selection", action="store_true",
                   help="Save directions/activations/metadata only. Required for matched-prompt runs "
                        "where there is no held-out val set.")
    p.add_argument("--out-dir", default=None,
                   help="Override output directory. Default: results/<model>/ for default prompts, "
                        "results/<model>/matched_<name>/ for matched.")
    args = p.parse_args()

    ensure_dirs()
    splits, auto_out, source_label = resolve_prompt_source(args)
    out_dir = Path(args.out_dir) if args.out_dir else auto_out

    if source_label.startswith("matched:") and not args.skip_selection:
        print("WARNING: matched-prompt run with --skip-selection NOT set. Layer selection on "
              "train==val==test is not meaningful. Proceeding anyway.", flush=True)

    harmless_cap = None if args.harmless_cap < 0 else args.harmless_cap

    print("Extraction config:")
    print(f"  model:               {args.model} ({MODEL_PATHS[args.model]})")
    print(f"  prompt source:       {source_label}")
    print(f"  position:            {args.position}")
    print(f"  system:              {args.system!r}")
    print(f"  harmless_cap:        {harmless_cap}")
    print(f"  ablation_all_layers: {args.ablation_all_layers}")
    print(f"  skip_selection:      {args.skip_selection}")
    print(f"  out_dir:             {out_dir or 'default per-model dir'}")
    print(f"  n harmful train:     {len(splits['harmful_train'])}")
    print(f"  n harmless train:    {len(splits['harmless_train'])}")
    print(flush=True)

    run_full_pipeline(
        model_path=MODEL_PATHS[args.model],
        splits=splits,
        out_dir=out_dir,
        position=args.position,
        system=args.system,
        harmless_cap=harmless_cap,
        ablation_all_layers=args.ablation_all_layers,
        skip_selection=args.skip_selection,
    )


if __name__ == "__main__":
    main()
