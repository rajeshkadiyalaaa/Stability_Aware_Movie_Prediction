import numpy as np
import pandas as pd

from sapr.v3_metrics import retrain_jaccard, user_metrics


def test_churn_split_and_update_overlap():
    g = pd.Series([0, 1, 2, 1, 1], index=[1, 2, 3, 4, 5], dtype=np.int8)
    df = user_metrics(np.array([7]), np.array([[1, 2, 4]]), {7: np.array([4])}, np.array([[0.4, 0.4, 0.2]]),
                      np.array([6]), g, prev=np.array([[1, 3, 5]]), returning=np.array([True]))
    r = df.iloc[0]
    assert np.isclose(r.upd_jaccard, 1 / 5)
    assert np.isclose(r.churn_unnec, 1 / 3) and np.isclose(r.churn_useful, 1 / 3)
    assert r.cal_stab > 0 and not np.isnan(r.miscal)


def test_non_returning_and_small_profile_get_nan():
    g = pd.Series([0], index=[1], dtype=np.int8)
    df = user_metrics(np.array([7]), np.array([[1, -1, -1]]), {7: np.array([1])}, np.array([[1.0, 0, 0]]),
                      np.array([2]), g, prev=np.array([[1, -1, -1]]), returning=np.array([False]))
    assert np.isnan(df.iloc[0].upd_jaccard) and np.isnan(df.iloc[0].miscal) and df.iloc[0].ndcg == 1.0


def test_retrain_jaccard_ignores_padding():
    assert retrain_jaccard(np.array([[1, 2, -1]]), np.array([[2, 1, -1]])).tolist() == [1.0]
