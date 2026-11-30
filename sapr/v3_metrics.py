"""Per-user accuracy, popularity calibration, churn and stability metrics for SAPR (spec §7).

All popularity measurements use the groups passed in (v2's groups), so an unchanged list never looks unstable because
a movie moved between groups.
"""
import numpy as np
import pandas as pd

from sapr.metrics import jaccard, ndcg_at_k, rbo_ext, recall_at_k
from sapr.popgroups import list_dist
from sapr.rerank import js_divergence

MIN_POS = 5


def _clean(row: np.ndarray) -> np.ndarray:
    return row[row >= 0]


def user_metrics(users: np.ndarray, lists: np.ndarray, rel: dict, P: np.ndarray, n_pos: np.ndarray,
                 groups: pd.Series, prev: np.ndarray | None, returning: np.ndarray) -> pd.DataFrame:
    K = lists.shape[1]
    rows = []
    for i, u in enumerate(users):
        L2 = _clean(lists[i])
        r = np.asarray(rel[int(u)])
        q2 = list_dist(L2, groups)
        row = dict(userId=int(u), n_pos=int(n_pos[i]), ndcg=ndcg_at_k(L2, r, K), recall=recall_at_k(L2, r, K),
                   miscal=js_divergence(P[i], q2) if n_pos[i] >= MIN_POS and len(L2) else np.nan,
                   H=q2[0], M=q2[1], T=q2[2], upd_jaccard=np.nan, upd_rbo=np.nan, churn_unnec=np.nan,
                   churn_useful=np.nan, cal_stab=np.nan)
        if prev is not None and returning[i]:
            L1 = _clean(prev[i])
            if len(L1):
                new = np.setdiff1d(L2, L1)
                hit = np.isin(new, r)
                row.update(upd_jaccard=jaccard(L1, L2), upd_rbo=rbo_ext(L1, L2, 0.9),
                           churn_unnec=float((~hit).sum()) / K, churn_useful=float(hit.sum()) / K,
                           cal_stab=js_divergence(list_dist(L1, groups), q2))
        rows.append(row)
    return pd.DataFrame(rows)


def retrain_jaccard(la: np.ndarray, lb: np.ndarray) -> np.ndarray:
    return np.array([jaccard(_clean(a), _clean(b)) for a, b in zip(la, lb)])
