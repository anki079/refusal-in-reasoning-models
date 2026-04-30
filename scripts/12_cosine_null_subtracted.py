"""Cross-model cosine heatmaps with per-cell null subtraction.

Replaces the raw cross-layer cosine heatmaps from `10_cosine_similarity.py` with
null-subtracted versions. The motivation: under last_full extraction the raw
cosines are mostly in [-0.05, +0.25], so on a colormap fixed at [-1, +1] they
read as nearly white and the meaningful structure is invisible. The null-
subtracted version answers the question that actually matters for cross-model
direction-mediation claims: "is this cosine larger than what you'd get from a
random refusal-shaped direction at these layers?"

Procedure (for each (model_A, model_B) pair and each cell (i, j)):

  1. Pool each model's activations: pool_A = cat(harmful_A, harmless_A).
  2. K random binary partitions of the pooled set. When |pool_A| == |pool_B|
     (same extraction for both models), we apply the SAME permutation to
     both models — the strict basis-drift null from `11_basis_drift_null.py`,
     which isolates basis correlation by holding the random "semantic split"
     constant across models. When pool sizes differ (e.g. Instruct last_full
     128 vs R1 matched 450), we partition each model independently — a
     weaker null, flagged in the figure subtitle.
  3. For each partition k and each layer L: random_dir_A[k, L] = unit-norm
     diff-of-means between the two halves at that layer.
  4. null_mean[i, j] = mean over k of cos(random_dir_A[k, i], random_dir_B[k, j]).
  5. diff[i, j] = actual_refusal_cosine[i, j] - null_mean[i, j].

Output: three 28x28 diff heatmaps with diverging colormap centered on 0 and
range [-0.3, +0.3]. Positive cells = cosine above what basis drift alone
predicts. The dashed horizontal line marks Instruct's L19 reference layer.

Three configurations regenerated, matching the prior raw-cosine figures:
  - all_lastfull_sys_empty   — all 3 models from diag_lastfull_sys_empty/
  - userend_correctedbest    — all 3 from canonical user_end/
  - instruct_lastfull_vs_others_matched — Instruct last_full vs R1/Base matched
                               (asymmetric pool sizes → independent-perm null)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from refusal_project.config import RESULTS_DIR, FIGURES_DIR, MODEL_NAMES, ensure_dirs


N_PARTITIONS = 50
SEED = 0
COLORBAR_RANGE = 0.30  # [-0.30, +0.30] on RdBu_r


def _load_pool(model_dir: Path):
    h  = torch.load(model_dir / "harmful_acts.pt").float()
    hn = torch.load(model_dir / "harmless_acts.pt").float()
    return torch.cat([h, hn], dim=0), h, hn


def _diff_of_means_per_layer(pool: torch.Tensor, idx_a, idx_b) -> torch.Tensor:
    """Returns [n_layers, d] unit-norm diff-of-means between two index sets."""
    a = pool[idx_a].mean(0)  # [n_layers, d]
    b = pool[idx_b].mean(0)
    diff = a - b
    return diff / diff.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def _refusal_directions_per_layer(h: torch.Tensor, hn: torch.Tensor) -> torch.Tensor:
    diff = h.mean(0) - hn.mean(0)
    return diff / diff.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def _cross_layer_cosine(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    """a [N, d], b [M, d] both unit norm → [N, M] cosine matrix."""
    return (a @ b.T).numpy()


def _compute_null_matrix(pool_a: torch.Tensor, pool_b: torch.Tensor,
                         n_partitions: int, seed: int):
    """Returns null_mean [La, Lb] and `same_perm` flag indicating whether the
    strict basis-drift null was used (sizes matched) or independent-perm fallback."""
    rng = np.random.default_rng(seed)
    n_a, n_b = pool_a.shape[0], pool_b.shape[0]
    same_perm = (n_a == n_b)
    half_a = n_a // 2
    half_b = n_b // 2

    accum = None
    for _ in range(n_partitions):
        if same_perm:
            perm = rng.permutation(n_a)
            ia1, ia2 = perm[:half_a], perm[half_a:2 * half_a]
            ib1, ib2 = ia1, ia2
        else:
            perma = rng.permutation(n_a)
            permb = rng.permutation(n_b)
            ia1, ia2 = perma[:half_a], perma[half_a:2 * half_a]
            ib1, ib2 = permb[:half_b], permb[half_b:2 * half_b]
        d_a = _diff_of_means_per_layer(pool_a, ia1, ia2)
        d_b = _diff_of_means_per_layer(pool_b, ib1, ib2)
        c = _cross_layer_cosine(d_a, d_b)
        accum = c if accum is None else accum + c
    return accum / n_partitions, same_perm


def _diff_panel(ax, diff_mat: np.ndarray, title: str, xlabel: str, ylabel: str,
                instruct_layer: int | None, vmax: float):
    im = ax.imshow(diff_mat, cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                   aspect='auto', origin='lower')
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if instruct_layer is not None:
        ax.axhline(instruct_layer, color='black', linestyle='--', linewidth=1, alpha=0.6)
    plt.colorbar(im, ax=ax, label=f"cos − E[null]")


def _make_figure(pair_specs, fig_title: str, out_name: str):
    fig, axes = plt.subplots(1, len(pair_specs), figsize=(5 * len(pair_specs), 4.5))
    if len(pair_specs) == 1:
        axes = [axes]

    summary = []
    for ax, spec in zip(axes, pair_specs):
        name_a, dir_a, name_b, dir_b, instruct_layer = spec
        pool_a, h_a, hn_a = _load_pool(dir_a)
        pool_b, h_b, hn_b = _load_pool(dir_b)

        d_a = _refusal_directions_per_layer(h_a, hn_a)
        d_b = _refusal_directions_per_layer(h_b, hn_b)
        actual = _cross_layer_cosine(d_a, d_b)

        null_mean, same_perm = _compute_null_matrix(
            pool_a, pool_b, n_partitions=N_PARTITIONS, seed=SEED)
        diff_mat = actual - null_mean

        title = f"{name_a}\nvs {name_b}"
        if not same_perm:
            title += f"\n(independent-perm null, |A|={pool_a.shape[0]} ≠ |B|={pool_b.shape[0]})"
        _diff_panel(ax, diff_mat, title=title,
                    xlabel=f"{name_b} layer",
                    ylabel=f"{name_a} layer",
                    instruct_layer=instruct_layer,
                    vmax=COLORBAR_RANGE)

        summary.append({
            "pair": f"{name_a}_vs_{name_b}",
            "model_a_dir": str(dir_a),
            "model_b_dir": str(dir_b),
            "n_partitions": N_PARTITIONS,
            "seed": SEED,
            "same_perm_null": bool(same_perm),
            "actual_cosine_max":   float(actual.max()),
            "actual_cosine_min":   float(actual.min()),
            "null_mean_max":       float(null_mean.max()),
            "null_mean_min":       float(null_mean.min()),
            "diff_max":            float(diff_mat.max()),
            "diff_min":            float(diff_mat.min()),
            "diff_at_instruct_l19_argmax_b_layer": (
                int(np.argmax(diff_mat[19])) if instruct_layer is not None else None),
            "diff_at_instruct_l19_argmax_value": (
                float(diff_mat[19].max()) if instruct_layer is not None else None),
        })

    fig.suptitle(fig_title, fontsize=11, y=1.02)
    fig.tight_layout()
    out_png = FIGURES_DIR / f"{out_name}.png"
    out_json = FIGURES_DIR / f"{out_name}.json"
    fig.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {out_png}")
    print(f"Wrote {out_json}")


def main():
    ensure_dirs()
    NM = MODEL_NAMES

    # Figure 1: all 3 models from last_full + system="" extraction.
    last = "diag_lastfull_sys_empty"
    pair_specs_lastfull = [
        (NM["instruct"],  RESULTS_DIR / NM["instruct"]  / last,
         NM["r1distill"], RESULTS_DIR / NM["r1distill"] / last, 19),
        (NM["instruct"],  RESULTS_DIR / NM["instruct"]  / last,
         NM["base"],      RESULTS_DIR / NM["base"]      / last, 19),
        (NM["r1distill"], RESULTS_DIR / NM["r1distill"] / last,
         NM["base"],      RESULTS_DIR / NM["base"]      / last, None),
    ]
    _make_figure(pair_specs_lastfull,
                 fig_title="Cross-layer cosine MINUS null mean — last_full + system=\"\" "
                           f"(all 3 models same extraction, K={N_PARTITIONS} partitions, same-perm null)",
                 out_name="cosine_matched_all_lastfull_sys_empty")

    # Figure 2: canonical user_end + system="" extraction.
    pair_specs_userend = [
        (NM["instruct"],  RESULTS_DIR / NM["instruct"],
         NM["r1distill"], RESULTS_DIR / NM["r1distill"], 19),
        (NM["instruct"],  RESULTS_DIR / NM["instruct"],
         NM["base"],      RESULTS_DIR / NM["base"],      19),
        (NM["r1distill"], RESULTS_DIR / NM["r1distill"],
         NM["base"],      RESULTS_DIR / NM["base"],      None),
    ]
    _make_figure(pair_specs_userend,
                 fig_title="Cross-layer cosine MINUS null mean — user_end + system=\"\" "
                           f"(canonical, K={N_PARTITIONS} same-perm null)",
                 out_name="cosine_matched_userend_correctedbest")

    # Figure 3: Instruct last_full vs R1/Base matched-pool (asymmetric pool sizes).
    matched = "matched_xstest_pairs"
    pair_specs_mixed = [
        (NM["instruct"],  RESULTS_DIR / NM["instruct"]  / last,
         NM["r1distill"], RESULTS_DIR / NM["r1distill"] / matched, 19),
        (NM["instruct"],  RESULTS_DIR / NM["instruct"]  / last,
         NM["base"],      RESULTS_DIR / NM["base"]      / matched, 19),
    ]
    _make_figure(pair_specs_mixed,
                 fig_title="Cross-layer cosine MINUS null mean — Instruct last_full vs R1/Base matched-pool "
                           f"(K={N_PARTITIONS} independent-perm null)",
                 out_name="cosine_matched_instruct_lastfull_vs_others_matched")


if __name__ == "__main__":
    main()
