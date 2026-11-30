import numpy as np

from sapr.stable import decay_weights, gate_mu, recent_profiles, shuffle_within_deciles, taste_stability, zscore_rows


def test_zscore_rows_standardises_and_handles_constant_rows():
    Z = zscore_rows(np.array([[1., 2., 3.], [5., 5., 5.]]))
    assert np.isclose(Z[0].mean(), 0) and np.isclose(Z[0].std(), 1)
    assert np.array_equal(Z[1], np.zeros(3))


def test_decay_weights_half_life():
    assert np.allclose(decay_weights(3, 1.0), [0.25, 0.5, 1.0])


def test_recent_profiles_weighted_mean_drops_unknown_and_empty():
    V = np.array([[1., 0.], [0., 1.]])
    ids = np.array([10, 20])
    hist = {1: np.array([10, 20]), 2: np.array([99]), 3: np.array([], dtype=np.int64)}
    P = recent_profiles(V, ids, np.array([1, 2, 3]), hist, 1.0)
    assert np.allclose(P[0], [0.5 / 1.5, 1 / 1.5])
    assert np.array_equal(P[1], [0, 0]) and np.array_equal(P[2], [0, 0])


def test_taste_stability_bounds_and_threshold():
    V = np.array([[1., 0.], [0., 1.]])
    ids = np.array([10, 20])
    u = np.array([1])
    assert np.isclose(taste_stability(V, ids, u, {1: np.array([10] * 12)})[0], 1.0)
    assert np.isclose(taste_stability(V, ids, u, {1: np.array([10] * 6 + [20] * 6)})[0], 0.0)
    assert np.isnan(taste_stability(V, ids, u, {1: np.array([10] * 9)})[0])


def test_gate_mu_identity_monotone_nan_and_clip():
    s = np.array([0.1, 0.5, 0.9, np.nan])
    assert np.allclose(gate_mu(0.4, s, 0.0), 0.4)
    g = gate_mu(0.4, s, 0.6)
    assert g[0] < g[1] < g[2] and g[3] == 0.4 and np.all((g >= 0) & (g <= 1))
    assert np.all(gate_mu(0.9, s[:3], 0.6) <= 1.0)


def test_shuffle_within_deciles_preserves_values_per_decile():
    n_pos = np.repeat(np.arange(10), 20) + 10
    s = np.linspace(0, 1, 200)
    out = shuffle_within_deciles(s, n_pos, np.random.default_rng(1))
    for d in range(10):
        m = n_pos == d + 10
        assert np.allclose(np.sort(out[m]), np.sort(s[m]))
    assert not np.allclose(out, s)
    assert np.array_equal(out, shuffle_within_deciles(s, n_pos, np.random.default_rng(1)))


def test_shuffle_within_deciles_keeps_nan():
    s = np.array([np.nan, 0.2, 0.4, 0.6])
    out = shuffle_within_deciles(s, np.array([5, 5, 5, 5]), np.random.default_rng(0))
    assert np.isnan(out[0]) and np.allclose(np.sort(out[1:]), [0.2, 0.4, 0.6])


# ---------------------------------------------------------------- Task 2: consensus lists
import pytest  # noqa: E402

from sapr.candidates import Factors  # noqa: E402
from sapr.stable import stable_lists  # noqa: E402

IDS = np.array([10, 20, 30, 40])


def _f(user_vec, V, ids=IDS, users=(1,)):
    return Factors(np.array(users), np.array([user_vec] * len(users), dtype=np.float32), ids,
                   np.asarray(V, dtype=np.float32))


def _run(members, hist=None, mu=1.0, exclude=None, K=3, M=0, batch=512, users=(1,)):
    users = np.array(users)
    return stable_lists(members, users, hist or {}, np.full(len(users), mu), 10.0, IDS,
                        exclude or {}, K=K, M=M, batch=batch)


def test_stable_lists_excludes_rated_and_breaks_ties_by_movie_id():
    f = _f([1.0], [[1.0], [1.0], [1.0], [1.0]])
    lists, _ = _run([f], exclude={1: np.array([10])})
    assert lists[0].tolist() == [20, 30, 40]


def test_identical_members_equal_single_member():
    f = _f([1.0, 0.5], [[0.1, 0.9], [0.8, 0.2], [0.3, 0.3], [0.9, 0.9]])
    hist = {1: np.array([20, 40])}
    a, _ = _run([f], hist=hist, mu=0.4)
    b, _ = _run([f, f, f], hist=hist, mu=0.4)
    assert np.array_equal(a, b)


def test_member_missing_catalogue_item_is_never_recommended():
    f1 = _f([1.0], [[0.1], [0.2], [5.0], [0.3]])
    f2 = _f([1.0], [[0.1], [0.2], [0.3]], ids=np.array([10, 20, 40]))
    lists, _ = _run([f1, f2])
    assert 30 not in lists[0]


def test_zero_positive_user_gets_finite_long_only_list():
    f = _f([1.0], [[0.4], [0.1], [0.3], [0.2]])
    lists, _ = _run([f], hist={1: np.array([], dtype=np.int64)}, mu=1.0, K=4)
    assert lists[0].tolist() == [10, 30, 40, 20]


def test_user_missing_from_factors_raises():
    f = _f([1.0], [[0.4], [0.1], [0.3], [0.2]])
    with pytest.raises(ValueError, match="user 999"):
        _run([f], users=(999,))


def test_batch_size_does_not_change_results():
    rng = np.random.default_rng(0)
    users = (1, 2, 3, 4, 5)
    f = Factors(np.array(users), rng.normal(size=(5, 3)).astype(np.float32), IDS,
                rng.normal(size=(4, 3)).astype(np.float32))
    hist = {u: rng.choice(IDS, 3) for u in users}
    a, pa = _run([f], hist=hist, mu=0.5, M=3, batch=1, users=users)
    b, pb = _run([f], hist=hist, mu=0.5, M=3, batch=512, users=users)
    assert np.array_equal(a, b) and np.array_equal(pa.items, pb.items) and np.allclose(pa.r_norm, pb.r_norm)


def test_pool_sorted_and_normalised():
    f = _f([1.0], [[0.4], [0.1], [0.3], [0.2]])
    _, pool = _run([f], M=3)
    assert pool.items[0].tolist() == [10, 30, 40]
    r = pool.r_norm[0]
    assert np.all(np.diff(r) <= 0) and r.min() >= 0 and r.max() <= 1
