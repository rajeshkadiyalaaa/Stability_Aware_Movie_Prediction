"""v2 stability-aware scoring: temporal profiles, taste stability, gate, retrain consensus (spec §6)."""
import numpy as np
import pandas as pd


def zscore_rows(S: np.ndarray) -> np.ndarray:
    """Standardise each row; a constant row becomes all zeros."""
    S = np.asarray(S, dtype=np.float64)
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True)
    out = np.zeros_like(S)
    ok = sd[:, 0] > 0
    out[ok] = (S[ok] - mu[ok]) / sd[ok]
    return out


def decay_weights(n: int, half_life: float) -> np.ndarray:
    """w_t = 0.5 ** ((n - 1 - t) / H): the most recent positive has weight 1."""
    return 0.5 ** ((n - 1 - np.arange(n)) / half_life)


def _known(h: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
    """Row indices into item_ids of the history movies the member knows, in history order."""
    h = np.asarray(h, dtype=np.int64)
    pos = np.searchsorted(item_ids, h)
    pos = np.clip(pos, 0, len(item_ids) - 1)
    return pos[item_ids[pos] == h] if len(h) else pos[:0]


def recent_profiles(V: np.ndarray, item_ids: np.ndarray, users: np.ndarray, hist: dict,
                    half_life: float) -> np.ndarray:
    """Exponentially decayed mean item vector over each user's time-ordered positives."""
    P = np.zeros((len(users), V.shape[1]))
    for i, u in enumerate(users):
        idx = _known(hist.get(int(u), np.array([], dtype=np.int64)), item_ids)
        if len(idx):
            w = decay_weights(len(idx), half_life)
            P[i] = w @ V[idx] / w.sum()
    return P


def taste_stability(V: np.ndarray, item_ids: np.ndarray, users: np.ndarray, hist: dict,
                    min_pos: int = 10) -> np.ndarray:
    """Cosine between the mean normalised vector of the last k = min(10, n//2) positives and of the earlier ones."""
    Vn = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    s = np.full(len(users), np.nan)
    for i, u in enumerate(users):
        idx = _known(hist.get(int(u), np.array([], dtype=np.int64)), item_ids)
        n = len(idx)
        if n < min_pos:
            continue
        k = min(10, n // 2)
        a, b = Vn[idx[:-k]].mean(0), Vn[idx[-k:]].mean(0)
        s[i] = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))
    return s


def gate_mu(mu_hat: float, s: np.ndarray, beta: float) -> np.ndarray:
    """mu_u = clip(mu_hat + beta * (pct(s_u) - 0.5), 0, 1); NaN stability keeps mu_hat."""
    s = np.asarray(s, dtype=np.float64)
    mu = np.full(len(s), float(mu_hat))
    ok = ~np.isnan(s)
    if ok.any():
        pct = pd.Series(s[ok]).rank(pct=True).to_numpy()
        mu[ok] = np.clip(mu_hat + beta * (pct - 0.5), 0.0, 1.0)
    return mu


def shuffle_within_deciles(s: np.ndarray, n_pos: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute finite stability scores among users in the same history-size decile; NaN stays NaN."""
    s = np.asarray(s, dtype=np.float64)
    out = s.copy()
    ok = np.flatnonzero(~np.isnan(s))
    if len(ok) == 0:
        return out
    # value-based deciles: users with the same history size always share a bin
    dec = pd.qcut(pd.Series(np.asarray(n_pos)[ok], dtype=float), 10, labels=False, duplicates="drop").to_numpy()
    for d in np.unique(dec):
        idx = ok[dec == d]
        out[idx] = s[rng.permutation(idx)]
    return out


def _topk_rows(S: np.ndarray, ids: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per row: the k best finite scores, score descending then movieId ascending; -1 / -inf padding."""
    items = np.full((S.shape[0], k), -1, dtype=np.int64)
    scores = np.full((S.shape[0], k), -np.inf)
    for r in range(S.shape[0]):
        fin = np.flatnonzero(np.isfinite(S[r]))
        if len(fin) == 0:
            continue
        if len(fin) > k:
            # keep every candidate tied with the k-th best so the movieId tie-break is exact
            kth = np.partition(S[r, fin], len(fin) - k)[len(fin) - k]
            fin = fin[S[r, fin] >= kth]
        order = fin[np.lexsort((ids[fin], -S[r, fin]))][:k]
        items[r, : len(order)] = ids[order]
        scores[r, : len(order)] = S[r, order]
    return items, scores


def stable_lists(members: list, users: np.ndarray, hist: dict, mu_u: np.ndarray, half_life: float,
                 catalogue: np.ndarray, exclude: dict, K: int = 10, M: int = 0, batch: int = 512):
    """Retrain-consensus lists (spec §6.2-6.3).

    Each member scores mu_u * z(long) + (1 - mu_u) * z(recent) over its own items (z per user), the scores are
    mapped onto `catalogue` by movieId (a movie any member lacks gets -inf), averaged over members, previously
    rated movies are set to -inf, and the top K are returned. With M > 0 a Pool of the top-M consensus
    candidates (r_norm = min-max of the consensus score) is returned too.
    """
    from sapr.candidates import Pool, _normalise

    users = np.asarray(users, dtype=np.int64)
    catalogue = np.asarray(catalogue, dtype=np.int64)
    mu_u = np.asarray(mu_u, dtype=np.float64)
    maps = []
    for f in members:
        pos = np.clip(np.searchsorted(f.item_ids, catalogue), 0, len(f.item_ids) - 1)
        present = f.item_ids[pos] == catalogue
        upos = np.clip(np.searchsorted(f.user_ids, users), 0, len(f.user_ids) - 1)
        missing = users[f.user_ids[upos] != users]
        if len(missing):
            raise ValueError(f"user {int(missing[0])} missing from member factors")
        maps.append((pos, present, upos))
    lists = np.full((len(users), K), -1, dtype=np.int64)
    pool_items = np.full((len(users), M), -1, dtype=np.int64) if M else None
    pool_r = np.full((len(users), M), -np.inf) if M else None
    for start in range(0, len(users), batch):
        sl = slice(start, start + batch)
        bu, bmu = users[sl], mu_u[sl][:, None]
        total = np.zeros((len(bu), len(catalogue)))
        for f, (pos, present, upos) in zip(members, maps):
            zl = zscore_rows(f.U[upos[sl]].astype(np.float64) @ f.V.T.astype(np.float64))
            R = recent_profiles(f.V.astype(np.float64), f.item_ids, bu, hist, half_life)
            zr = zscore_rows(R @ f.V.T.astype(np.float64))
            s = bmu * zl + (1 - bmu) * zr
            mapped = np.where(present, s[:, pos], -np.inf)
            total += mapped
        total /= len(members)
        for r, u in enumerate(bu):
            ex = np.asarray(exclude.get(int(u), ()), dtype=np.int64)
            if len(ex):
                p = np.clip(np.searchsorted(catalogue, ex), 0, len(catalogue) - 1)
                total[r, p[catalogue[p] == ex]] = -np.inf
        lists[sl], _ = _topk_rows(total, catalogue, K)
        if M:
            it, sc = _topk_rows(total, catalogue, M)
            pool_items[sl] = it
            pool_r[sl] = np.vstack([_normalise(row) for row in sc])
    return lists, (Pool(users, pool_items, pool_r) if M else None)
