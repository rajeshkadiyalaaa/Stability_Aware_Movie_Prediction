import numpy as np

from sapr.sapr_rerank import sapr_rerank


def _one(items, r, g, p=(1 / 3, 1 / 3, 1 / 3), prev=None, lam=0.0, eta=0.0, K=3, cal=True):
    return sapr_rerank(np.array([items]), np.array([r], float), np.array([g], np.int8), np.array([p]),
                       np.array([cal]), None if prev is None else np.array([prev]), lam, eta, K)[0]


def test_lambda_zero_eta_zero_is_relevance_order_with_movie_tiebreak():
    assert _one([30, 10, 20, 40], [0.5, 1.0, 0.5, 0.1], [0, 0, 0, 0]).tolist() == [10, 20, 30]


def test_calibration_pulls_in_tail_items():
    out = _one([1, 2, 3, 4], [1.0, 0.9, 0.8, 0.2], [0, 0, 0, 2], p=(0.0, 0.0, 1.0), lam=100.0)
    assert out[0] == 4


def test_continuity_keeps_previous_items():
    out = _one([1, 2, 3, 4], [1.0, 0.9, 0.8, 0.7], [0, 0, 0, 0], prev=[4, 3, -1], eta=1.0)
    assert set(out[:2]) == {3, 4}


def test_users_without_previous_list_ignore_eta():
    a = _one([1, 2, 3, 4], [1.0, 0.9, 0.8, 0.7], [0, 0, 0, 0], prev=[-1, -1, -1], eta=5.0)
    assert a.tolist() == [1, 2, 3]


def test_small_profile_users_skip_calibration():
    out = _one([1, 2, 3, 4], [1.0, 0.9, 0.8, 0.2], [0, 0, 0, 2], p=(0, 0, 1), lam=100.0, cal=False)
    assert out.tolist() == [1, 2, 3]


def test_short_pool_is_padded_and_excluded_prev_cannot_return():
    out = _one([5, 6, -1, -1], [1.0, 0.5, -np.inf, -np.inf], [0, 0, 0, 0], prev=[9, -1, -1], eta=5.0)
    assert out.tolist() == [5, 6, -1]
