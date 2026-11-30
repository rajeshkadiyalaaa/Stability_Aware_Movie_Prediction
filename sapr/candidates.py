"""Batched top-M candidate pools from exported factors (§5.4)."""
from dataclasses import dataclass

import numpy as np

from sapr.config import M as DEFAULT_M


@dataclass
class Factors:
    user_ids: np.ndarray   # (nu,)
    U: np.ndarray          # (nu, r) float32
    item_ids: np.ndarray   # (ni,) sorted ascending
    V: np.ndarray          # (ni, r) float32

    def save(self, path) -> None:
        np.savez(path, user_ids=self.user_ids, U=self.U, item_ids=self.item_ids, V=self.V)

    @classmethod
    def load(cls, path) -> "Factors":
        z = np.load(path)
        return cls(z["user_ids"], z["U"], z["item_ids"], z["V"])


@dataclass
class Pool:
    user_ids: np.ndarray   # (N,)
    items: np.ndarray      # (N, M) movieIds, -1 padding
    r_norm: np.ndarray     # (N, M) min-max normalised scores, -inf padding

    def save(self, path) -> None:
        np.savez(path, user_ids=self.user_ids, items=self.items, r_norm=self.r_norm)

    @classmethod
    def load(cls, path) -> "Pool":
        z = np.load(path)
        return cls(z["user_ids"], z["items"], z["r_norm"])

    def subset(self, users: np.ndarray) -> "Pool":
        idx = np.searchsorted(self.user_ids, users)
        return Pool(self.user_ids[idx], self.items[idx], self.r_norm[idx])


def _normalise(s: np.ndarray) -> np.ndarray:
    out = np.full(s.shape, -np.inf)
    finite = np.isfinite(s)
    if not finite.any():
        return out
    lo, hi = s[finite].min(), s[finite].max()
    out[finite] = 0.5 if hi == lo else (s[finite] - lo) / (hi - lo)
    return out


def generate(f: Factors, users: np.ndarray, exclude: dict[int, np.ndarray],
             M: int = DEFAULT_M, batch: int = 512) -> Pool:
    """Score every training-catalogue item, drop excluded ones, keep the best M.

    Order inside a pool is raw score descending, then movieId ascending.
    """
    users = np.sort(np.asarray(users))
    uidx = np.searchsorted(f.user_ids, users)
    assert np.array_equal(f.user_ids[uidx], users), "every user needs a factor"
    ni = len(f.item_ids)
    k = min(M, ni)
    items = np.full((len(users), M), -1, dtype=np.int64)
    r_norm = np.full((len(users), M), -np.inf)
    for start in range(0, len(users), batch):
        sl = slice(start, start + batch)
        scores = (f.U[uidx[sl]] @ f.V.T).astype(np.float64)
        for row, u in enumerate(users[sl]):
            ex = exclude.get(int(u))
            if ex is not None and len(ex):
                pos = np.searchsorted(f.item_ids, ex)
                pos = pos[(pos < ni) & (f.item_ids[np.minimum(pos, ni - 1)] == ex)]
                scores[row, pos] = -np.inf
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k] if k < ni else np.tile(np.arange(ni), (len(scores), 1))
        for row in range(len(top)):
            s = scores[row, top[row]]
            ids = f.item_ids[top[row]]
            order = np.lexsort((ids, -s))
            s, ids = s[order], ids[order]
            keep = np.isfinite(s)
            n_keep = int(keep.sum())
            items[start + row, :n_keep] = ids[keep]
            r_norm[start + row, :n_keep] = _normalise(s[keep])
    return Pool(users, items, r_norm)
