"""Ranking, calibration, exposure and list-sensitivity metrics (§5.10)."""
import numpy as np

from sapr.config import G
from sapr.rerank import js_divergence


def relevant_items(heldout: np.ndarray, catalogue: np.ndarray) -> np.ndarray:
    """Held-out relevant items restricted to the training catalogue (sorted)."""
    return np.intersect1d(heldout, catalogue)


def recall_at_k(rec: np.ndarray, rel: np.ndarray, k: int) -> float:
    return len(np.intersect1d(rec[:k], rel)) / len(rel)


def ndcg_at_k(rec: np.ndarray, rel: np.ndarray, k: int) -> float:
    hits = np.isin(rec[:k], rel)
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(discounts[: len(hits)][hits]))
    idcg = float(np.sum(discounts[: min(k, len(rel))]))
    return dcg / idcg


def group_shares(rec_groups: np.ndarray) -> np.ndarray:
    return np.bincount(rec_groups, minlength=G) / len(rec_groups)


def calibration_js(p: np.ndarray, rec_groups: np.ndarray) -> float:
    return js_divergence(p, group_shares(rec_groups))


def calibration_tvd(p: np.ndarray, rec_groups: np.ndarray) -> float:
    return 0.5 * float(np.abs(p - group_shares(rec_groups)).sum())


def coverage(all_recs, catalogue_size: int) -> float:
    return len(np.unique(np.concatenate(list(all_recs)))) / catalogue_size


def mean_log_pop(rec: np.ndarray, counts) -> float:
    return float(np.mean(np.log1p([counts[i] for i in rec])))


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = set(a.tolist()), set(b.tolist())
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def rbo_ext(a: np.ndarray, b: np.ndarray, p: float = 0.9) -> float:
    """Extrapolated rank-biased overlap (Webber et al., 2010) for two lists of equal depth."""
    k = min(len(a), len(b))
    if k == 0:
        return 1.0
    seen_a, seen_b, overlap, total = set(), set(), 0, 0.0
    for d in range(1, k + 1):
        x, y = a[d - 1], b[d - 1]
        if x == y:
            overlap += 1
        else:
            overlap += (x in seen_b) + (y in seen_a)
        seen_a.add(x)
        seen_b.add(y)
        total += overlap / d * p ** d
    return overlap / k * p ** k + (1 - p) / p * total
