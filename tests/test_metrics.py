import numpy as np
import pytest

from sapr.metrics import (calibration_js, calibration_tvd, coverage, group_shares, jaccard,
                          mean_log_pop, ndcg_at_k, rbo_ext, recall_at_k, relevant_items)


def test_ndcg_hand_case():
    assert ndcg_at_k(np.array([1, 2, 3]), np.array([1, 3]), 10) == pytest.approx(1.5 / (1 + 1 / np.log2(3)))


def test_ndcg_ideal_uses_min_k():
    rec = np.arange(1, 11)
    assert ndcg_at_k(rec, np.arange(1, 21), 10) == pytest.approx(1.0)


def test_recall_hand_case():
    assert recall_at_k(np.array([1, 2, 3]), np.array([3, 4, 5, 6]), 10) == pytest.approx(0.25)


def test_rbo_identical_is_one():
    a = np.arange(10)
    assert rbo_ext(a, a) == pytest.approx(1.0)


def test_rbo_disjoint_is_zero():
    assert rbo_ext(np.arange(10), np.arange(10, 20)) == pytest.approx(0.0)


def test_rbo_partial_between():
    v = rbo_ext(np.arange(10), np.array([0, 1, 2, 3, 4, 15, 16, 17, 18, 19]))
    assert 0 < v < 1


def test_jaccard():
    assert jaccard(np.array([1, 2, 3]), np.array([2, 3, 4])) == pytest.approx(0.5)


def test_calibration_measures():
    p = np.array([0.5, 0.5, 0.0])
    assert calibration_js(p, np.array([0, 1])) == pytest.approx(0.0)
    assert calibration_tvd(p, np.array([2, 2])) == pytest.approx(1.0)
    assert np.allclose(group_shares(np.array([0, 0, 2, 2])), [0.5, 0, 0.5])


def test_coverage_and_pop():
    assert coverage([np.array([1, 2]), np.array([2, 3])], 10) == pytest.approx(0.3)
    counts = {1: 0, 2: np.e - 1}
    assert mean_log_pop(np.array([1, 2]), counts) == pytest.approx(0.5)


def test_eligibility_ignores_unseen_items():
    assert list(relevant_items(np.array([5, 7, 9]), np.array([1, 5, 9]))) == [5, 9]
