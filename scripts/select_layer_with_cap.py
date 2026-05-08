"""Offline re-selection of the best refusal direction layer using the saved
per-layer ablated harmful + harmless scores.

Requires `layer_scores.pt` and `layer_scores_harmless.pt` to be present in
the model's output directory (both are saved by `scripts/01_extract_directions.py`).
"""
import argparse
import json
import torch

from refusal_project.config import MODEL_NAMES, RESULTS_DIR, ensure_dirs
from refusal_project.directions import select_layer_with_cap


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODEL_NAMES))
    p.add_argument("--harmless-cap", type=float, default=0.05)
    p.add_argument("--baseline-harmless", type=float, default=None,
                   help="Override baseline harmless refusal (otherwise read from results.json)")
    args = p.parse_args()

    ensure_dirs()
    name = MODEL_NAMES[args.model]
    out_dir = RESULTS_DIR / name

    sh_path  = out_dir / "layer_scores.pt"
    shn_path = out_dir / "layer_scores_harmless.pt"
    res_path = out_dir / "results.json"

    if not sh_path.exists() or not shn_path.exists():
        raise SystemExit(
            f"Missing {sh_path} or {shn_path}. Run scripts/01_extract_directions.py "
            f"first — it saves both per-layer harmful and harmless ablation scores."
        )

    sh  = torch.load(sh_path).tolist()
    shn = torch.load(shn_path).tolist()

    if args.baseline_harmless is None:
        with open(res_path) as f:
            res = json.load(f)
        baseline_hn = res.get("selection_baseline_harmless", res.get("baseline_harmless_refusal"))
        if baseline_hn is None:
            raise SystemExit(f"Could not read baseline harmless from {res_path}; pass --baseline-harmless")
    else:
        baseline_hn = args.baseline_harmless

    best = select_layer_with_cap(sh, shn, baseline_hn=baseline_hn, harmless_cap=args.harmless_cap)
    print(f"\nModel: {name}")
    print(f"Baseline harmless: {baseline_hn:.2%}")
    print(f"Cap: harmless ablated <= {baseline_hn + args.harmless_cap:.2%}")
    print(f"\nLayer-by-layer (harmful → harmless):")
    for L, (h, hn) in enumerate(zip(sh, shn)):
        within = "✓" if hn <= baseline_hn + args.harmless_cap else "✗"
        marker = " ←" if L == best else ""
        print(f"  L{L:>2}  harmful={h:.2%}  harmless={hn:.2%}  {within}{marker}")
    print(f"\nSelected best layer (with cap): {best}")

    # Re-save best_direction with new selection
    candidates = torch.load(out_dir / "directions.pt")
    new_best = candidates[best]
    out_path = out_dir / f"best_direction_capped_{int(args.harmless_cap*100)}pct.pt"
    torch.save(new_best, out_path)
    print(f"Saved capped-selection direction: {out_path}")


if __name__ == "__main__":
    main()
