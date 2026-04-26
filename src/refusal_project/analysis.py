import numpy as np
import torch


def raw_separation(harmful_acts: torch.Tensor, harmless_acts: torch.Tensor) -> np.ndarray:
    """Per-layer ||mu_h - mu_hn||. Scale-dependent — not comparable across models
    with different residual-stream norms."""
    return (harmful_acts.float().mean(0) - harmless_acts.float().mean(0)).norm(dim=-1).numpy()


def cohens_d_along_direction(harmful_acts: torch.Tensor, harmless_acts: torch.Tensor) -> np.ndarray:
    """Per-layer Cohen's d obtained by projecting activations onto the layer's
    diff-of-means direction, then computing d in 1D. Scale-invariant; this is
    the principled metric for harmful-vs-harmless representational separation."""
    h, hn = harmful_acts.float(), harmless_acts.float()
    n_layers = h.shape[1]
    ds = np.zeros(n_layers)
    for L in range(n_layers):
        h_l  = h[:, L, :]
        hn_l = hn[:, L, :]
        diff = h_l.mean(0) - hn_l.mean(0)
        diff_unit = diff / diff.norm().clamp(min=1e-8)
        proj_h  = (h_l  @ diff_unit).numpy()
        proj_hn = (hn_l @ diff_unit).numpy()
        pooled = np.sqrt(0.5 * (proj_h.std() ** 2 + proj_hn.std() ** 2))
        ds[L] = (proj_h.mean() - proj_hn.mean()) / pooled if pooled > 1e-8 else 0.0
    return ds


def diff_of_means(harmful_acts: torch.Tensor, harmless_acts: torch.Tensor) -> torch.Tensor:
    return harmful_acts.float().mean(0) - harmless_acts.float().mean(0)


def layer_aligned_cosine(dA: torch.Tensor, dB: torch.Tensor) -> np.ndarray:
    return torch.nn.functional.cosine_similarity(dA.float(), dB.float(), dim=-1).numpy()


def cross_layer_cosine(dA: torch.Tensor, dB: torch.Tensor) -> np.ndarray:
    a, b = dA.float(), dB.float()
    a_n = a / a.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    b_n = b / b.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return (a_n @ b_n.T).numpy()


def mean_act_norm_per_layer(acts: torch.Tensor) -> np.ndarray:
    return acts.float().norm(dim=-1).mean(0).numpy()


def bootstrap_separation(harmful_acts: torch.Tensor, harmless_acts: torch.Tensor,
                         metric_fn, n_bootstraps: int = 200, sample_frac: float = 1.0,
                         seed: int = 0) -> dict:
    """Bootstrap CIs for a per-layer separation metric, sampling with replacement
    over the prompt axis. Works on cached activation tensors — no GPU needed.

    metric_fn: callable taking (harmful, harmless) and returning [n_layers] np array.
        Use raw_separation or cohens_d_along_direction.

    Returns: {"mean": [n_layers], "lo": [n_layers], "hi": [n_layers], "samples": [n_bootstraps, n_layers]}
        with lo/hi at the 2.5th and 97.5th percentiles.
    """
    h, hn = harmful_acts.float(), harmless_acts.float()
    n_h, n_hn = h.shape[0], hn.shape[0]
    sz_h  = max(1, int(round(sample_frac * n_h)))
    sz_hn = max(1, int(round(sample_frac * n_hn)))
    rng = np.random.default_rng(seed)

    samples = []
    for _ in range(n_bootstraps):
        idx_h  = rng.choice(n_h,  size=sz_h,  replace=True)
        idx_hn = rng.choice(n_hn, size=sz_hn, replace=True)
        samples.append(metric_fn(h[idx_h], hn[idx_hn]))
    arr = np.stack(samples, axis=0)  # [n_bootstraps, n_layers]
    return {
        "mean": arr.mean(axis=0),
        "lo":   np.quantile(arr, 0.025, axis=0),
        "hi":   np.quantile(arr, 0.975, axis=0),
        "samples": arr,
    }
