import numpy as np

from sapr.candidates import Factors, Pool, generate


def factors(V, U=None, item_ids=None):
    V = np.asarray(V, dtype=np.float32)
    U = np.ones((1, V.shape[1]), dtype=np.float32) if U is None else np.asarray(U, dtype=np.float32)
    item_ids = np.arange(1, len(V) + 1) if item_ids is None else np.asarray(item_ids)
    return Factors(np.arange(1, len(U) + 1), U, item_ids, V)


def test_excluded_items_never_in_pool():
    f = factors([[5.0], [4.0], [3.0], [2.0]])
    pool = generate(f, np.array([1]), {1: np.array([1, 3])}, M=2)
    assert list(pool.items[0]) == [2, 4]


def test_pool_order_ties_by_movieId():
    f = factors([[1.0], [3.0], [3.0], [0.0]], item_ids=[10, 30, 20, 40])
    pool = generate(f, np.array([1]), {}, M=3)
    assert list(pool.items[0]) == [20, 30, 10]
    assert pool.r_norm[0, 0] == 1.0 and pool.r_norm[0, 2] == 0.0


def test_constant_scores_normalise_to_half():
    f = factors([[1.0], [1.0], [1.0]])
    pool = generate(f, np.array([1]), {}, M=3)
    assert np.all(pool.r_norm[0] == 0.5)


def test_pool_padding_never_selected():
    f = factors([[1.0], [2.0], [3.0], [4.0]])
    pool = generate(f, np.array([1]), {1: np.array([4])}, M=5)
    assert list(pool.items[0]) == [3, 2, 1, -1, -1]
    assert np.all(np.isneginf(pool.r_norm[0, 3:]))


def test_generate_batches_match_unbatched():
    rng = np.random.default_rng(0)
    f = factors(rng.normal(size=(50, 4)), U=rng.normal(size=(7, 4)))
    users = np.arange(1, 8)
    exc = {2: np.array([1, 2, 3]), 5: np.array([10])}
    a, b = generate(f, users, exc, M=10, batch=2), generate(f, users, exc, M=10, batch=1000)
    assert np.array_equal(a.items, b.items) and np.allclose(a.r_norm, b.r_norm)


def test_pool_roundtrip(tmp_path):
    f = factors([[1.0], [2.0]])
    pool = generate(f, np.array([1]), {}, M=2)
    pool.save(tmp_path / "p.npz")
    q = Pool.load(tmp_path / "p.npz")
    assert np.array_equal(q.items, pool.items)
