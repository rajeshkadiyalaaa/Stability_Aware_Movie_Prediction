"""Interaction-share popularity groups (Abdollahpouri et al.) and user popularity profiles (spec §5).

H (0) = items whose cumulative share of interactions is <= 0.20, T (2) = items whose cumulative share is > 0.80,
M (1) = the rest. Items are sorted by interaction count (descending), ties by movieId (ascending).
"""
import numpy as np
import pandas as pd

HEAD_SHARE, TAIL_SHARE = 0.20, 0.80


def interaction_groups(counts: pd.Series) -> pd.Series:
    df = pd.DataFrame({"movieId": counts.index.to_numpy(), "n": counts.to_numpy()})
    df = df.sort_values(["n", "movieId"], ascending=[False, True], kind="mergesort")
    cum = df.n.cumsum().to_numpy() / df.n.sum()
    g = np.ones(len(df), dtype=np.int8)
    g[cum <= HEAD_SHARE + 1e-12] = 0
    g[cum > TAIL_SHARE + 1e-12] = 2
    return pd.Series(g, index=df.movieId.to_numpy(), dtype=np.int8)


def group_of(items: np.ndarray, groups: pd.Series, default: int = 1) -> np.ndarray:
    return groups.reindex(np.asarray(items)).fillna(default).to_numpy(np.int8)


def user_profiles(pos: pd.DataFrame, groups: pd.Series, users: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    users = np.asarray(users)
    g = group_of(pos.movieId.to_numpy(), groups)
    counts = pd.crosstab(pos.userId.to_numpy(), g).reindex(index=users, columns=[0, 1, 2], fill_value=0).fillna(0)
    C = counts.to_numpy(dtype=np.float64)
    n = C.sum(1)
    P = np.divide(C, n[:, None], out=np.zeros_like(C), where=n[:, None] > 0)
    return P, n.astype(np.int64)


def list_dist(items: np.ndarray, groups: pd.Series) -> np.ndarray:
    items = np.asarray(items)
    items = items[items >= 0]
    if len(items) == 0:
        return np.zeros(3)
    return np.bincount(group_of(items, groups), minlength=3)[:3] / len(items)
