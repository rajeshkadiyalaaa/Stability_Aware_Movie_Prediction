"""Stability-aware popularity re-ranking (spec §6.2).

Greedy list construction: at each step pick the candidate maximising
    S(i) = r_norm(i) - lam * JS2(p_u, q(L + {i})) + eta * 1[i in prev_u]
The lam term applies only to users flagged in `apply_cal` (>= 5 positives); the eta term only to users with a previous
list. lam = eta = 0 returns the candidates in relevance order. Ties go to the lower movieId.
"""
import numpy as np

from sapr.rerank import js_divergence

G = 3


def sapr_rerank(items: np.ndarray, r_norm: np.ndarray, groups: np.ndarray, P: np.ndarray, apply_cal: np.ndarray,
                prev: np.ndarray | None, lam: float, eta: float, K: int = 10) -> np.ndarray:
    N = items.shape[0]
    out = np.full((N, K), -1, dtype=np.int64)
    eye = np.eye(G)
    for u in range(N):
        it, r, g = items[u], r_norm[u], groups[u]
        avail = (it >= 0) & np.isfinite(r)
        use_cal = bool(lam) and bool(apply_cal[u])
        bonus = np.zeros(len(it))
        if eta and prev is not None:
            pv = prev[u][prev[u] >= 0]
            if len(pv):
                bonus = eta * np.isin(it, pv)
        counts = np.zeros(G)
        for t in range(1, K + 1):
            if not avail.any():
                break
            score = r + bonus
            if use_cal:
                js = np.array([js_divergence(P[u], (counts + eye[c]) / t) for c in range(G)])
                score = score - lam * js[g]
            score = np.where(avail, score, -np.inf)
            best = score.max()
            cand = np.flatnonzero(score == best)
            b = cand[np.argmin(it[cand])]
            out[u, t - 1] = it[b]
            avail[b] = False
            counts[g[b]] += 1
    return out
