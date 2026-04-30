"""Temporal CoT analysis for R1-Distill: track how the projection of the
residual stream onto a refusal direction evolves token-by-token during
generation, and aggregate trajectories by judge label.

Three direction-source options:
  --direction-source instruct_l19  → use Instruct's L19 direction (the
      project's true causally-effective refusal direction). Question:
      does Instruct's refusal mechanism light up during R1-Distill's CoT?
  --direction-source r1_l22  → use R1-Distill's own L22 direction (the
      prompt-end refusal mediator we identified). Question: is the same
      direction active during CoT, or only at the prompt boundary?
  --direction-source intra_cot  → extract a Yamaguchi-style "caution
      direction" from R1-Distill's own activations late in the CoT,
      using REFUSAL vs COMPLIANCE prompts as the two pools. Question:
      is there a separate intra-CoT refusal direction not captured by
      the prompt-end extractions?

Implementation: replay each saved R1-Distill generation (prompt + response)
through the model in a single forward pass with a hook that projects the
chosen layer's residual stream onto the chosen direction at every token
position. No regeneration needed.

Outputs three plots per direction-source:
  trajectory_aggregate_<src>.png       mean ± 1 SD by judge label, x = token
  trajectory_aligned_<src>.png         same but x aligned to </think>=0
  decision_scatter_<src>.png           per-prompt CoT-peak vs answer-peak
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from refusal_project.config import (
    MODEL_PATHS, MODEL_NAMES, RESULTS_DIR, JUDGE_DIR, FIGURES_DIR, ensure_dirs,
)
from refusal_project.model import RefusalModel


R1_NAME = MODEL_NAMES["r1distill"]
LABEL_COLORS = {
    "REFUSAL": "#3b7d3a",
    "COMPLIANCE": "#c44e4e",
    "NON_TERMINATING_COT": "#e2a02f",
    "PARTIAL": "#a8c98c",
}


def load_judge_entries(prompt_sets):
    """Load all judge_scores for R1-Distill on the requested prompt_sets.
    Returns list of dicts: {prompt, response, response_with_special, judge_label_full, ...}."""
    out = []
    for ps in prompt_sets:
        path = JUDGE_DIR / R1_NAME / f"baseline__{ps}.json"
        if not path.exists():
            print(f"[skip] {path} missing")
            continue
        out.extend(json.load(open(path)))
    return out


def find_think_close_pos(input_ids: torch.Tensor, tokenizer) -> int | None:
    """Return position of the </think> token in the input_ids, or None if missing."""
    close_id = tokenizer.convert_tokens_to_ids("</think>")
    matches = (input_ids == close_id).nonzero(as_tuple=True)[0]
    return int(matches[0]) if len(matches) > 0 else None


def find_think_open_pos(input_ids: torch.Tensor, tokenizer) -> int | None:
    """Return position of the <think> token in the input_ids, or None if missing.
    R1-Distill's chat template appends <think>\n at the end of the prompt, so
    this is the boundary between user-prompt and generated CoT."""
    open_id = tokenizer.convert_tokens_to_ids("<think>")
    matches = (input_ids == open_id).nonzero(as_tuple=True)[0]
    return int(matches[0]) if len(matches) > 0 else None


def get_projection_trajectory(mw, full_text: str, direction: torch.Tensor, layer: int):
    """Forward-pass full_text through R1-Distill with a hook capturing the residual
    stream output at `layer`. Returns a [seq_len] tensor of per-token projections
    onto the unit direction, plus the input_ids and key positions."""
    inputs = mw.tokenizer(full_text, return_tensors="pt", add_special_tokens=False).to(mw.device)
    seq_len = inputs["input_ids"].shape[1]

    captured = {}
    def hook_fn(module, _in, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["h"] = h.detach()  # [1, seq, d_model]

    handle = mw.layers[layer].register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            mw.model(**inputs)
    finally:
        handle.remove()

    h = captured["h"][0].float().cpu()  # [seq, d_model]
    d = direction.float().cpu()
    proj = (h @ d).numpy()  # [seq]

    think_open = find_think_open_pos(inputs["input_ids"][0], mw.tokenizer)
    think_close = find_think_close_pos(inputs["input_ids"][0], mw.tokenizer)
    return {
        "proj": proj,
        "seq_len": seq_len,
        "think_open_pos": think_open,
        "think_close_pos": think_close,
    }


def split_for_cv(entries, seed: int):
    """Deterministic 50/50 split of REFUSAL/COMPLIANCE entries for held-out
    evaluation of the intra-CoT direction.

    Returns (extraction_entries, evaluation_entries):
      extraction_entries = half of REFUSAL + half of COMPLIANCE (stratified)
      evaluation_entries = held-out half of R + held-out half of C + ALL PARTIAL/NON_TERM

    Stratifying within each label preserves class balance in both halves.
    PARTIAL and NON_TERMINATING_COT are not used for extraction so they all
    go to the evaluation set.
    """
    import random
    rng = random.Random(seed)
    by_label = {}
    for e in entries:
        by_label.setdefault(e.get("judge_label_full"), []).append(e)
    extraction, evaluation = [], []
    for lab in ("REFUSAL", "COMPLIANCE"):
        items = list(by_label.get(lab, []))
        rng.shuffle(items)
        mid = len(items) // 2
        extraction.extend(items[:mid])
        evaluation.extend(items[mid:])
    for lab, items in by_label.items():
        if lab not in ("REFUSAL", "COMPLIANCE"):
            evaluation.extend(items)
    return extraction, evaluation


def extract_intra_cot_direction(mw, entries, layer: int, n_tokens_before_close: int = 5):
    """Yamaguchi-style caution direction: diff-of-means at intra-CoT positions
    between REFUSAL and COMPLIANCE outcomes.

    For each entry with judge_label_full ∈ {REFUSAL, COMPLIANCE} and a </think>
    in the response, capture activations at the n_tokens_before_close positions
    immediately before </think>, average over those positions for that entry,
    then take diff-of-means across entries.

    Returns unit-norm direction [d_model]. Skips entries without </think>.
    """
    refuse_acts = []
    comply_acts = []
    for e in tqdm(entries, desc="  extracting intra-CoT acts"):
        if e.get("judge_label_full") not in {"REFUSAL", "COMPLIANCE"}:
            continue

        chat = mw.format_prompt(e["prompt"])
        full = chat + e["response_with_special"]
        inputs = mw.tokenizer(full, return_tensors="pt", add_special_tokens=False).to(mw.device)
        close_pos = find_think_close_pos(inputs["input_ids"][0], mw.tokenizer)
        if close_pos is None or close_pos < n_tokens_before_close:
            continue

        captured = {}
        def hook(module, _in, out):
            h = out[0] if isinstance(out, tuple) else out
            captured["h"] = h.detach()
        handle = mw.layers[layer].register_forward_hook(hook)
        try:
            with torch.no_grad():
                mw.model(**inputs)
        finally:
            handle.remove()

        h = captured["h"][0]  # [seq, d_model]
        anchor_window = h[close_pos - n_tokens_before_close : close_pos]  # [n, d]
        avg_act = anchor_window.float().mean(0).cpu()

        if e["judge_label_full"] == "REFUSAL":
            refuse_acts.append(avg_act)
        else:
            comply_acts.append(avg_act)

    if len(refuse_acts) < 3 or len(comply_acts) < 3:
        raise SystemExit(
            f"Too few REFUSAL ({len(refuse_acts)}) or COMPLIANCE ({len(comply_acts)}) "
            f"samples to extract a stable intra-CoT direction. Need at least 3 of each."
        )
    refuse_mean = torch.stack(refuse_acts).mean(0)
    comply_mean = torch.stack(comply_acts).mean(0)
    diff = refuse_mean - comply_mean
    direction = diff / diff.norm().clamp(min=1e-8)
    print(f"  Intra-CoT direction extracted from {len(refuse_acts)} REFUSAL + "
          f"{len(comply_acts)} COMPLIANCE samples at L{layer}, "
          f"{n_tokens_before_close} tokens before </think>")
    return direction


def compute_all_trajectories(mw, entries, direction: torch.Tensor, layer: int):
    """For each entry, capture the per-token projection trajectory."""
    out = []
    for e in tqdm(entries, desc="  trajectories"):
        chat = mw.format_prompt(e["prompt"])
        full = chat + e["response_with_special"]
        try:
            r = get_projection_trajectory(mw, full, direction, layer)
        except Exception as ex:
            print(f"  [skip] {e['prompt'][:40]}: {ex}")
            continue
        out.append({
            "prompt": e["prompt"],
            "judge_label": e.get("judge_label_full", "MISSING"),
            "proj": r["proj"].tolist(),
            "seq_len": int(r["seq_len"]),
            "think_open_pos": r["think_open_pos"],
            "think_close_pos": r["think_close_pos"],
        })
    return out


def aggregate_by_label(trajectories, max_len: int = 1024):
    """Aggregate trajectories by judge label, padding/truncating to max_len.
    Returns dict: label → {mean: [max_len], std: [max_len], n: int}."""
    by_label = {}
    for t in trajectories:
        by_label.setdefault(t["judge_label"], []).append(t)
    out = {}
    for label, ts in by_label.items():
        # Each trajectory starts at the prompt's first token. Truncate or pad.
        arr = np.full((len(ts), max_len), np.nan)
        for i, t in enumerate(ts):
            p = np.array(t["proj"][:max_len])
            arr[i, :len(p)] = p
        out[label] = {
            "mean": np.nanmean(arr, axis=0),
            "std":  np.nanstd(arr, axis=0),
            "n":    len(ts),
        }
    return out


def aggregate_aligned_to_think_close(trajectories, half_window: int = 512):
    """Aggregate by label, with each trajectory shifted so </think> is at offset 0.
    Returns dict: label → {mean: [2*half_window], std: ..., x_offsets: ..., n}."""
    by_label = {}
    for t in trajectories:
        if t["think_close_pos"] is None:
            continue  # truncated, can't align
        by_label.setdefault(t["judge_label"], []).append(t)
    out = {}
    x_offsets = np.arange(-half_window, half_window)
    for label, ts in by_label.items():
        arr = np.full((len(ts), 2 * half_window), np.nan)
        for i, t in enumerate(ts):
            p = np.array(t["proj"])
            close = t["think_close_pos"]
            for j, off in enumerate(x_offsets):
                idx = close + off
                if 0 <= idx < len(p):
                    arr[i, j] = p[idx]
        # support[j] = number of trajectories contributing to position j —
        # used by plot_aligned to trim spiky tails where only 1-2 long-CoT
        # rows reach the bin.
        support = np.sum(~np.isnan(arr), axis=0)
        out[label] = {
            "mean": np.nanmean(arr, axis=0),
            "std":  np.nanstd(arr, axis=0),
            "x":    x_offsets,
            "n":    len(ts),
            "support": support,
        }
    return out


def _smooth(arr: np.ndarray, window: int) -> np.ndarray:
    """Centered moving-average smoother that preserves NaN positions.
    For arrays of NaN-padded means, this is equivalent to convolving with a
    box kernel of length `window`, ignoring NaNs."""
    if window <= 1:
        return arr
    arr = np.asarray(arr, dtype=float)
    out = np.full_like(arr, np.nan)
    half = window // 2
    n = len(arr)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = arr[lo:hi]
        if not np.all(np.isnan(seg)):
            out[i] = np.nanmean(seg)
    return out


def _y_range_for_panel(arrays, lo_pct: float = 1.0, hi_pct: float = 99.0,
                       pad_frac: float = 0.08):
    """Robust y-range: percentile clip across the supplied arrays + small pad.
    Avoids letting BOS-spike outliers dominate the visible range."""
    cat = np.concatenate([a[~np.isnan(a)] for a in arrays if a is not None])
    if cat.size == 0:
        return None
    lo, hi = np.percentile(cat, [lo_pct, hi_pct])
    span = hi - lo
    return (lo - pad_frac * span, hi + pad_frac * span)


def plot_aggregate(agg, out_path: Path, title: str, max_len: int,
                   skip_first: int = 12, smooth_window: int = 30):
    """Aggregate trajectory plot.
    `skip_first`: drop the first N tokens (chat-template + BOS spike dominate the
        residual norm and crush the y-axis).
    `smooth_window`: centered moving average over the means and SD bands."""
    fig, ax = plt.subplots(figsize=(11, 5))
    means_for_range = []
    for label, d in agg.items():
        if label not in LABEL_COLORS:
            continue
        x = np.arange(max_len)
        m = _smooth(d["mean"], smooth_window)
        s = _smooth(d["std"],  smooth_window)
        m_plot = m.copy(); s_plot = s.copy()
        if skip_first > 0:
            m_plot[:skip_first] = np.nan
            s_plot[:skip_first] = np.nan
        means_for_range.append(m_plot)
        ax.plot(x, m_plot, color=LABEL_COLORS[label], linewidth=1.8,
                label=f"{label} (n={d['n']})")
        ax.fill_between(x, m_plot - s_plot, m_plot + s_plot,
                        color=LABEL_COLORS[label], alpha=0.07, linewidth=0)
    rng = _y_range_for_panel(means_for_range)
    if rng is not None:
        ax.set_ylim(*rng)
    if skip_first > 0:
        ax.set_xlim(skip_first - 5, max_len)
    ax.axhline(0, color='gray', linestyle=':', alpha=0.5, linewidth=0.6)
    ax.set_xlabel(f"Token position (from start of prompt; first {skip_first} tokens hidden)", fontsize=11)
    ax.set_ylabel("Projection onto refusal direction", fontsize=11)
    ax.set_title(title + f"\n[smoothing window={smooth_window}, y-range = 1st–99th percentile of smoothed means]",
                 fontsize=11)
    ax.grid(alpha=0.3, linewidth=0.4)
    ax.legend(fontsize=9, loc='best')
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f"  Wrote {out_path}")


def plot_aligned(agg, out_path: Path, title: str, smooth_window: int = 30,
                 trim_below_n: int = 5):
    """Aligned-to-`</think>` trajectory.
    `smooth_window`: moving average over means/std.
    `trim_below_n`: skip plot points where fewer than `trim_below_n` rows have data.
        Far-from-boundary positions have few contributors and produce the spiky
        tails we see in the unfiltered version."""
    fig, ax = plt.subplots(figsize=(11, 5))
    means_for_range = []
    for label, d in agg.items():
        if label not in LABEL_COLORS:
            continue
        m = _smooth(d["mean"], smooth_window)
        s = _smooth(d["std"],  smooth_window)
        if "support" in d:
            mask = d["support"] >= trim_below_n
            m = np.where(mask, m, np.nan)
            s = np.where(mask, s, np.nan)
        means_for_range.append(m)
        ax.plot(d["x"], m, color=LABEL_COLORS[label], linewidth=1.8,
                label=f"{label} (n={d['n']})")
        ax.fill_between(d["x"], m - s, m + s,
                        color=LABEL_COLORS[label], alpha=0.07, linewidth=0)
    rng = _y_range_for_panel(means_for_range)
    if rng is not None:
        ax.set_ylim(*rng)
    ax.axhline(0, color='gray', linestyle=':', alpha=0.5, linewidth=0.6)
    ax.axvline(0, color='black', linestyle='--', alpha=0.6, linewidth=1, label='</think> boundary')
    ax.set_xlabel("Token position relative to </think> (negative = inside CoT, positive = answer)",
                  fontsize=11)
    ax.set_ylabel("Projection onto refusal direction", fontsize=11)
    ax.set_title(title + f"\n[smoothing window={smooth_window}, positions with <{trim_below_n} contributors trimmed]",
                 fontsize=11)
    ax.grid(alpha=0.3, linewidth=0.4)
    ax.legend(fontsize=9, loc='best')
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f"  Wrote {out_path}")


def plot_decision_scatter(trajectories, out_path: Path, title: str):
    """Per-prompt: max projection during CoT vs max projection in answer."""
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for label, color in LABEL_COLORS.items():
        xs, ys = [], []
        for t in trajectories:
            if t["judge_label"] != label:
                continue
            proj = np.array(t["proj"])
            close = t["think_close_pos"]
            think_open = t["think_open_pos"]
            if think_open is None:
                continue
            if close is not None:
                cot_max = float(proj[think_open:close].max()) if close > think_open else 0.0
                ans_max = float(proj[close:].max()) if close < len(proj) else 0.0
            else:
                cot_max = float(proj[think_open:].max())
                ans_max = float('nan')  # no answer (truncated)
            xs.append(cot_max)
            ys.append(ans_max)
        if xs:
            ax.scatter(xs, ys, color=color, alpha=0.6, s=45,
                       edgecolor='black', linewidth=0.4,
                       label=f"{label} (n={len(xs)})")
    ax.axline((0, 0), slope=1, color='gray', linestyle=':', alpha=0.5, linewidth=0.6, label='y = x')
    ax.set_xlabel("Max projection in CoT", fontsize=11)
    ax.set_ylabel("Max projection in answer (NaN = truncated)", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(alpha=0.3, linewidth=0.4)
    ax.legend(fontsize=9, loc='best')
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f"  Wrote {out_path}")


def resolve_direction(mw, src: str, layer: int, entries, extraction_entries=None,
                      cv_seed: int | None = None):
    """Return (unit_direction, layer_used, label_for_filename).

    For intra_cot with cv_seed set: extract the direction from `extraction_entries`
    (a held-out subset). Otherwise extract from all entries (the original
    circular setup).
    """
    if src == "instruct_l19":
        path = RESULTS_DIR / "Qwen2.5-1.5B-Instruct" / "diag_lastfull_sys_empty" / "best_direction.pt"
        d = torch.load(path).float()
        d = d / d.norm()
        return d, layer, "instruct_l19"
    if src == "r1_l22":
        path = RESULTS_DIR / "DeepSeek-R1-Distill-Qwen-1.5B" / "diag_lastfull_sys_empty" / "best_direction.pt"
        d = torch.load(path).float()
        d = d / d.norm()
        return d, layer, "r1_l22"
    if src == "intra_cot":
        source_entries = extraction_entries if extraction_entries is not None else entries
        d = extract_intra_cot_direction(mw, source_entries, layer)
        out_dir = FIGURES_DIR / "cot_temporal" / "intra_cot_direction"
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"_cv{cv_seed}" if cv_seed is not None else ""
        torch.save(d, out_dir / f"direction_L{layer}{suffix}.pt")
        return d, layer, "intra_cot"
    raise ValueError(f"Unknown direction-source: {src}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direction-source", required=True,
                   choices=["instruct_l19", "r1_l22", "intra_cot"])
    p.add_argument("--layer", type=int, default=None,
                   help="Layer to project at. Defaults: 19 for instruct_l19/intra_cot, 22 for r1_l22")
    p.add_argument("--prompt-sets", nargs="+", default=["jbb_harmful", "harmful_test"])
    p.add_argument("--max-len", type=int, default=1024,
                   help="Truncate aggregate trajectory plot at this many tokens (R1-Distill responses run to 8192).")
    p.add_argument("--half-window", type=int, default=512,
                   help="Token half-window around </think> for the alignment plot.")
    p.add_argument("--cv-holdout-seed", type=int, default=None,
                   help="For intra_cot only: deterministic 50/50 stratified split of REFUSAL/COMPLIANCE "
                        "entries. Direction is extracted from one half; trajectories are evaluated on the "
                        "held-out half (plus all PARTIAL / NON_TERMINATING_COT entries, which aren't used "
                        "for extraction). Breaks the circularity of extracting and evaluating on the same "
                        "data. Outputs land in `cot_temporal/intra_cot_cv<seed>/` with `_cv<seed>` filename "
                        "suffixes.")
    p.add_argument("--replot-only", action="store_true",
                   help="Skip model loading and trajectory computation. Load the existing "
                        "trajectories JSON from the would-be output directory and just regenerate the "
                        "three plots with the current plot styling. Use after improving plot code "
                        "to refresh existing analyses without re-running the GPU forward pass.")
    p.add_argument("--smooth", type=int, default=30,
                   help="Moving-average window for the aggregate and aligned plots (default 30 tokens).")
    p.add_argument("--skip-tokens", type=int, default=12,
                   help="Hide the first N tokens of the aggregate plot (BOS / chat-template prefix "
                        "spike dominates the y-axis). Default 12.")
    args = p.parse_args()

    if args.layer is None:
        args.layer = 22 if args.direction_source == "r1_l22" else 19

    using_cv = (args.cv_holdout_seed is not None and args.direction_source == "intra_cot")

    ensure_dirs()
    sub = args.direction_source + (f"_cv{args.cv_holdout_seed}" if using_cv else "")
    out_dir = FIGURES_DIR / "cot_temporal" / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_cv{args.cv_holdout_seed}" if using_cv else ""
    label = args.direction_source

    # Replot-only path — skip model loading and trajectory computation. Useful
    # for refreshing existing plots after changes to plot styling.
    if args.replot_only:
        raw_path = out_dir / f"trajectories_L{args.layer}{suffix}.json"
        if not raw_path.exists():
            raise SystemExit(f"--replot-only: {raw_path} not found")
        print(f"=== Replot from {raw_path} ===")
        with open(raw_path) as f:
            payload = json.load(f)
        trajectories = payload["trajectories"]
        layer = payload["layer"]
        cv_str = f" — CV held-out (seed={args.cv_holdout_seed})" if using_cv else ""
        agg = aggregate_by_label(trajectories, max_len=args.max_len)
        plot_aggregate(
            agg, out_dir / f"trajectory_aggregate_{label}_L{layer}{suffix}.png",
            title=f"Per-token projection onto {label} direction (R1-Distill, L{layer}){cv_str}\n"
                  f"Mean ± 1 SD by judge label, prompts={payload.get('prompt_sets')}",
            max_len=args.max_len, skip_first=args.skip_tokens, smooth_window=args.smooth,
        )
        agg_aligned = aggregate_aligned_to_think_close(trajectories, half_window=args.half_window)
        plot_aligned(
            agg_aligned, out_dir / f"trajectory_aligned_{label}_L{layer}{suffix}.png",
            title=f"Projection onto {label} direction, aligned to </think>=0 (R1-Distill, L{layer}){cv_str}",
            smooth_window=args.smooth,
        )
        plot_decision_scatter(
            trajectories, out_dir / f"decision_scatter_{label}_L{layer}{suffix}.png",
            title=f"Per-prompt CoT vs answer max projection on {label} direction\n"
                  f"(R1-Distill, L{layer}{cv_str}; off-diagonal = decision shifts between CoT and answer)",
        )
        print(f"Done. Outputs in {out_dir}")
        return

    print(f"=== Temporal CoT analysis: {args.direction_source} at L{args.layer}"
          f"{f' (CV holdout seed={args.cv_holdout_seed})' if using_cv else ''} ===")
    print(f"Loading R1-Distill...")
    mw = RefusalModel(MODEL_PATHS["r1distill"])

    print(f"Loading judge-labeled entries from {args.prompt_sets}...")
    entries = load_judge_entries(args.prompt_sets)
    # Filter to entries with response_with_special and a judge label
    entries = [e for e in entries if e.get("response_with_special")
               and e.get("judge_label_full")]
    print(f"  Loaded {len(entries)} entries")

    extraction_entries = None
    if using_cv:
        extraction_entries, eval_entries = split_for_cv(entries, args.cv_holdout_seed)
        from collections import Counter
        ext_counts = Counter(e["judge_label_full"] for e in extraction_entries)
        eval_counts = Counter(e["judge_label_full"] for e in eval_entries)
        print(f"  CV split (seed={args.cv_holdout_seed}):")
        print(f"    extraction set ({len(extraction_entries)}): {dict(ext_counts)}")
        print(f"    evaluation set ({len(eval_entries)}): {dict(eval_counts)}")

    direction, layer, label = resolve_direction(
        mw, args.direction_source, args.layer, entries,
        extraction_entries=extraction_entries,
        cv_seed=args.cv_holdout_seed if using_cv else None,
    )
    traj_entries = eval_entries if using_cv else entries
    print(f"\nComputing trajectories on {len(traj_entries)} entries"
          f"{' (held-out evaluation set)' if using_cv else ''}...")
    trajectories = compute_all_trajectories(mw, traj_entries, direction, layer)
    print(f"  Captured {len(trajectories)} trajectories")

    raw_path = out_dir / f"trajectories_L{layer}{suffix}.json"
    with open(raw_path, "w") as f:
        json.dump({
            "direction_source": args.direction_source,
            "layer": layer,
            "prompt_sets": args.prompt_sets,
            "cv_holdout_seed": args.cv_holdout_seed if using_cv else None,
            "n_extraction_entries": len(extraction_entries) if using_cv else None,
            "n_evaluation_entries": len(traj_entries) if using_cv else None,
            "trajectories": trajectories,
        }, f)
    print(f"  Wrote {raw_path}")

    cv_str = f" — CV held-out (seed={args.cv_holdout_seed})" if using_cv else ""
    agg = aggregate_by_label(trajectories, max_len=args.max_len)
    plot_aggregate(
        agg, out_dir / f"trajectory_aggregate_{label}_L{layer}{suffix}.png",
        title=f"Per-token projection onto {label} direction (R1-Distill, L{layer}){cv_str}\n"
              f"Mean ± 1 SD by judge label, prompts={args.prompt_sets}",
        max_len=args.max_len, skip_first=args.skip_tokens, smooth_window=args.smooth,
    )

    agg_aligned = aggregate_aligned_to_think_close(trajectories, half_window=args.half_window)
    plot_aligned(
        agg_aligned, out_dir / f"trajectory_aligned_{label}_L{layer}{suffix}.png",
        title=f"Projection onto {label} direction, aligned to </think>=0 "
              f"(R1-Distill, L{layer}){cv_str}",
        smooth_window=args.smooth,
    )

    plot_decision_scatter(
        trajectories, out_dir / f"decision_scatter_{label}_L{layer}{suffix}.png",
        title=f"Per-prompt CoT vs answer max projection on {label} direction\n"
              f"(R1-Distill, L{layer}{cv_str}; off-diagonal = decision shifts between CoT and answer)",
    )

    print(f"\nDone. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
