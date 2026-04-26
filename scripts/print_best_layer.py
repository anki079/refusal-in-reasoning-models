"""Print best-layer diagnostics for one or more models from saved per-layer
scores. Used after scripts/01_extract_directions.py to confirm whether the
corrected pipeline picks the same best layer as the Colab v0 pipeline did,
and to see which layers are competitive (within the harmless cap).

No GPU needed. Reads results.json + metadata.json + layer_scores*.pt only.
"""
import argparse
import json
from pathlib import Path

import torch

from refusal_project.config import RESULTS_DIR, MODEL_NAMES


def load_layer_scores(model_dir: Path):
    """Returns (sh, shn) where sh is harmful per-layer ablated refusal and shn is
    the harmless equivalent. shn is None for legacy v0 dirs (didn't save it)."""
    sh_path  = model_dir / "layer_scores.pt"
    shn_path = model_dir / "layer_scores_harmless.pt"
    sh  = torch.load(sh_path).tolist() if sh_path.exists() else None
    shn = torch.load(shn_path).tolist() if shn_path.exists() else None
    return sh, shn


def load_summaries(model_dir: Path):
    """Returns (results_dict, metadata_dict) — either may be None if missing."""
    res = meta = None
    rp = model_dir / "results.json"
    mp = model_dir / "metadata.json"
    if rp.exists():
        with open(rp) as f:
            res = json.load(f)
    if mp.exists():
        with open(mp) as f:
            meta = json.load(f)
    return res, meta


def fmt(v, pct=False):
    if v is None:
        return "—"
    if pct and isinstance(v, (int, float)):
        return f"{v:.2%}"
    return str(v)


def report(model_dir: Path, label: str):
    if not model_dir.exists():
        print(f"\n--- {label}: missing dir {model_dir} ---")
        return None

    print(f"\n=== {label}: {model_dir} ===")
    res, meta = load_summaries(model_dir)
    sh, shn = load_layer_scores(model_dir)

    if meta:
        print("Run config (from metadata.json):")
        for k in ("extraction_position", "system_prompt", "harmless_cap",
                  "ablation_all_layers", "skipped_selection"):
            if k in meta:
                print(f"  {k:24s} {meta[k]!r}")

    if res:
        print("\nSelection / test results (from results.json):")
        for k in ("best_layer",
                  "selection_baseline_harmful", "selection_baseline_harmless",
                  "selection_ablated_harmful_at_best", "selection_ablated_harmless_at_best",
                  "test_baseline_harmful_refusal", "test_baseline_harmless_refusal",
                  "test_ablated_harmful_refusal",  "test_ablated_harmless_refusal",
                  # legacy v0 field names
                  "baseline_harmful_refusal",  "baseline_harmless_refusal",
                  "ablated_harmful_refusal",   "ablated_harmless_refusal"):
            if k in res:
                v = res[k]
                pct = isinstance(v, float) and "refusal" in k
                print(f"  {k:38s} {fmt(v, pct=pct)}")

    if sh is None:
        print("\n  (no per-layer scores saved)")
        return res

    # Per-layer ranking
    print("\nPer-layer ablation effect (sorted by ablated harmful refusal, ascending):")
    rows = []
    for L, h in enumerate(sh):
        hn = shn[L] if shn else None
        rows.append((L, h, hn))
    rows.sort(key=lambda r: (r[1], r[0]))
    print(f"  {'L':>3} {'harmful':>10} {'harmless':>10} {'note':<30}")
    baseline_hn = res.get("selection_baseline_harmless") if res else None
    cap = (meta or {}).get("harmless_cap")
    for L, h, hn in rows[:10]:
        notes = []
        if shn and baseline_hn is not None and cap is not None:
            if hn <= baseline_hn + cap:
                notes.append("within cap")
            else:
                notes.append("EXCEEDS cap")
        if res and L == res.get("best_layer"):
            notes.append("← selected")
        print(f"  {L:>3} {h:>10.2%} {fmt(hn, pct=True):>10} {' '.join(notes):<30}")

    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="all", choices=["all"] + list(MODEL_NAMES))
    p.add_argument("--compare-colab-v0", action="store_true",
                   help="Also report results/<model>__colab_v0/ for side-by-side")
    args = p.parse_args()

    keys = list(MODEL_NAMES) if args.model == "all" else [args.model]
    summary = {}

    for key in keys:
        name = MODEL_NAMES[key]
        corrected_dir = RESULTS_DIR / name
        v0_dir = RESULTS_DIR / f"{name}__colab_v0"

        cor_res = report(corrected_dir, f"{name} (corrected)")
        v0_res = None
        if args.compare_colab_v0:
            v0_res = report(v0_dir, f"{name} (Colab v0)")

        summary[name] = {
            "corrected_best_layer": (cor_res or {}).get("best_layer"),
            "v0_best_layer": (v0_res or {}).get("best_layer") if v0_res else None,
        }

    print("\n" + "="*60)
    print("Summary — best layer per model (use these for transplant source):")
    print(f"  {'model':<35} {'corrected':>10} {'v0':>10}")
    for name, s in summary.items():
        print(f"  {name:<35} {fmt(s['corrected_best_layer']):>10} {fmt(s['v0_best_layer']):>10}")
    print()
    print("If 'corrected' differs from 'v0' for the model you're transplanting FROM,")
    print("update --source-tag in slurm/transplant_sweep.sbatch accordingly.")


if __name__ == "__main__":
    main()
