"""Jensen-Shannon calibration penalty and the stability-weighted greedy re-ranker (§5.7, §5.8)."""
import numpy as np

from sapr.config import G, K as DEFAULT_K


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Base-2 Jensen-Shannon divergence in [0, 1]; 0 * log 0 terms are zero."""
    mix = 0.5 * (p + q)

    def kl(a):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / mix[nz])))

    return 0.5 * kl(p) + 0.5 * kl(q)


def base_topk(items: np.ndarray, r_norm: np.ndarray, K: int = DEFAULT_K) -> np.ndarray:
    """First K real candidates in pool order (score desc, movieId asc)."""
    return items[items != -1][:K]


def greedy_rerank(items: np.ndarray, r_norm: np.ndarray, item_group: np.ndarray,
                  p: np.ndarray, s: float, lam: float, K: int = DEFAULT_K) -> np.ndarray:
    """Pick K items, each maximising S = r_norm - lam * s * JS[p, q(L + {i})].

    Only G distinct q(L + {i}) exist per step, so JS is computed once per group.
    Ties go to the lower movieId.
    """
    remaining = items != -1
    counts = np.zeros(G)
    chosen = []
    w = lam * s
    eye = np.eye(G)
    while len(chosen) < K and remaining.any():
        t = len(chosen) + 1
        if w:
            js = np.array([js_divergence(p, (counts + eye[g]) / t) for g in range(G)])
            score = r_norm - w * js[item_group]
        else:
            score = r_norm.copy()
        score = np.where(remaining, score, -np.inf)
        best = score.max()
        cand = np.flatnonzero(remaining & (score == best))
        j = cand[np.argmin(items[cand])]
        chosen.append(items[j])
        counts[item_group[j]] += 1
        remaining[j] = False
    return np.asarray(chosen, dtype=np.int64)
