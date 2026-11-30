import numpy as np
import pandas as pd

from sapr.v3 import select_continuity, select_cp, select_sapr


def test_select_cp_respects_floor_and_ties():
    g = pd.DataFrame(dict(lam=[0, 1, 2, 5], eta=0, ndcg=[0.20, 0.199, 0.197, 0.18], miscal=[0.17, 0.12, 0.12, 0.05],
                          upd_jaccard=0.5))
    assert select_cp(g) == 1


def test_select_sapr_constraints_and_fallback():
    g = pd.DataFrame(dict(lam=[5, 5, 10, 2], eta=[0.1, 0.3, 0.1, 0.5], ndcg=[0.196, 0.190, 0.195, 0.199],
                          miscal=[0.09, 0.10, 0.06, 0.15], upd_jaccard=[0.60, 0.80, 0.58, 0.90]))
    s = select_sapr(g, ndcg_b1=0.200, miscal_b1=0.17)
    assert (s["lam"], s["eta"], s["fallback"]) == (5, 0.1, False)
    s2 = select_sapr(g.assign(miscal=0.2), ndcg_b1=0.200, miscal_b1=0.17)
    assert s2["fallback"] and s2["eta"] == 0.5


def test_select_continuity_floor():
    g = pd.DataFrame(dict(lam=0, eta=[0, 0.1, 0.5], ndcg=[0.2, 0.196, 0.18], miscal=0.17,
                          upd_jaccard=[0.5, 0.6, 0.9]))
    assert select_continuity(g, ndcg_b1=0.2) == 0.1


def test_test_stage_refuses_without_selection(tmp_path, monkeypatch):
    import pytest
    from sapr import config as C
    from sapr.v3 import run_v3_test
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    with pytest.raises(FileNotFoundError):
        run_v3_test(None, 0, print)


def test_significance_rule():
    from sapr.v3 import significant
    assert significant((0.01, 0.002, 0.02), [0.01, 0.012, 0.008])
    assert not significant((0.01, -0.001, 0.02), [0.01, 0.01, 0.01])
    assert not significant((0.01, 0.002, 0.02), [0.01, -0.001, 0.02])


def test_ci_table_constant_difference():
    from sapr.v3 import ci_table
    rows = []
    for r in range(3):
        for u in range(1, 21):
            for run in "AB":
                rows.append(dict(method="X", userId=u, repeat=r, run=run, ndcg=0.3, miscal=0.05,
                                 upd_jaccard=0.7 if u % 2 else np.nan, retrain_jaccard=0.9))
                rows.append(dict(method="Y", userId=u, repeat=r, run=run, ndcg=0.2, miscal=0.10,
                                 upd_jaccard=0.5 if u % 2 else np.nan, retrain_jaccard=0.8))
    t = ci_table(pd.DataFrame(rows), [("X-Y", "X", "Y")]).set_index("metric")
    assert np.isclose(t.loc["ndcg", "mean"], 0.1) and t.loc["ndcg", "significant"]
    assert np.isclose(t.loc["miscal", "mean"], -0.05) and t.loc["upd_jaccard", "n"] == 10


def test_grid_summary_tail_share_is_a_scalar():
    from sapr.v3 import _summ
    cols = dict(ndcg=[0.1, 0.2], recall=0.1, miscal=0.1, upd_jaccard=0.5, upd_rbo=0.5, churn_unnec=0.3,
                churn_useful=0.1, cal_stab=0.04, H=0.2, M=0.5, T=[0.3, 0.1])
    s = _summ(pd.DataFrame(cols), pd.DataFrame(cols), np.array([0.8, 0.9]))
    assert np.isclose(s["T"], 0.2) and np.isclose(s["ndcg"], 0.15)
