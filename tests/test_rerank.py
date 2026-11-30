import numpy as np
import pytest

from sapr.rerank import base_topk, greedy_rerank, js_divergence


def random_pool(rng, m=100):
    items = np.sort(rng.choice(np.arange(1, 5000), m, replace=False))
    raw = rng.normal(size=m)
    order = np.lexsort((items, -raw))
    items, raw = items[order], raw[order]
    r = (raw - raw.min()) / (raw.max() - raw.min())
    return items, r, rng.integers(0, 3, m).astype(np.int8)


def test_js_identical_zero():
    assert js_divergence(np.array([0.2, 0.3, 0.5]), np.array([0.2, 0.3, 0.5])) == pytest.approx(0.0, abs=1e-12)


def test_js_bounds():
    assert js_divergence(np.array([1.0, 0, 0]), np.array([0, 0, 1.0])) == pytest.approx(1.0)


def test_js_zero_prob_finite():
    v = js_divergence(np.array([0.5, 0.5, 0.0]), np.array([0.0, 0.2, 0.8]))
    assert np.isfinite(v) and 0 <= v <= 1


def test_lambda_zero_recovers_base():
    rng = np.random.default_rng(0)
    for _ in range(200):
        items, r, g = random_pool(rng)
        p = rng.dirichlet(np.ones(3))
        assert np.array_equal(greedy_rerank(items, r, g, p, 1.0, 0.0), base_topk(items, r, 10))


def test_s_zero_recovers_base():
    items, r, g = random_pool(np.random.default_rng(1))
    assert np.array_equal(greedy_rerank(items, r, g, np.array([0, 0, 1.0]), 0.0, 1.0), base_topk(items, r, 10))


def test_selected_unique():
    rng = np.random.default_rng(2)
    items, r, g = random_pool(rng)
    out = greedy_rerank(items, r, g, np.array([0.1, 0.1, 0.8]), 1.0, 1.0)
    assert len(out) == 10 and len(set(out)) == 10 and set(out) <= set(items)


def test_high_lambda_moves_toward_profile():
    rng = np.random.default_rng(3)
    target = np.array([0, 0, 1.0])
    for _ in range(50):
        items, r, g = random_pool(rng)
        grp = dict(zip(items, g))
        def err(lst):
            return js_divergence(target, np.bincount([grp[i] for i in lst], minlength=3) / len(lst))
        assert err(greedy_rerank(items, r, g, target, 1.0, 1.0)) <= err(base_topk(items, r, 10))


def test_large_weight_matches_profile():
    items, r, g = random_pool(np.random.default_rng(3))
    grp = dict(zip(items, g))
    out = greedy_rerank(items, r, g, np.array([0, 0, 1.0]), 1.0, 100.0)
    assert all(grp[i] == 2 for i in out)


def test_padding_never_selected():
    items = np.array([5, 3, -1, -1])
    r = np.array([1.0, 0.0, -np.inf, -np.inf])
    out = greedy_rerank(items, r, np.array([0, 1, 0, 0], dtype=np.int8), np.array([0, 1.0, 0]), 1.0, 1.0, K=10)
    assert sorted(out) == [3, 5]


def test_ties_broken_by_movieId():
    items = np.array([9, 4, 7])
    r = np.array([0.5, 0.5, 0.5])
    out = greedy_rerank(items, r, np.zeros(3, dtype=np.int8), np.array([1.0, 0, 0]), 1.0, 0.0, K=3)
    assert list(out) == [4, 7, 9]
