import numpy as np

from sapr.stats import paired_bootstrap_ci


def test_bootstrap_ci_contains_mean_and_deterministic():
    d = np.random.default_rng(0).normal(0.1, 1, 500)
    m, lo, hi = paired_bootstrap_ci(d, 1000, 0)
    assert lo < m < hi and abs(m - d.mean()) < 1e-12
    assert paired_bootstrap_ci(d, 1000, 0) == (m, lo, hi)
