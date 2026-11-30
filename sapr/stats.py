"""Paired user-bootstrap confidence intervals (§5.11)."""
import numpy as np


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int, seed: int, alpha: float = 0.05,
                        chunk: int = 100) -> tuple[float, float, float]:
    """Mean of per-user paired differences and its percentile bootstrap interval."""
    diff = np.asarray(diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, n_boot, chunk):
        idx = rng.integers(0, len(diff), (min(chunk, n_boot - start), len(diff)))
        means.append(diff[idx].mean(axis=1))
    means = np.concatenate(means)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(diff.mean()), float(lo), float(hi)
