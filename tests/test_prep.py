from sapr.prep import RATING_SCHEMA, compute_cutoffs, dedupe, split, validate


def make(spark, rows):
    return spark.createDataFrame(rows, RATING_SCHEMA)


def test_validate_rejects_bad_rows(spark):
    df = make(spark, [(1, 1, 5.5, 1), (1, 2, 0.3, 2), (None, 3, 4.0, 3), (1, 4, 4.5, 4), (2, 5, 0.5, 5)])
    out, log = validate(df)
    assert out.count() == 2
    assert log["rejected"] == 3


def test_dedupe_exact_and_conflict(spark):
    df = make(spark, [(1, 1, 3.0, 10), (1, 1, 3.0, 10), (1, 1, 4.0, 20), (2, 1, 5.0, 30)])
    out, log = dedupe(df)
    assert log["exact_duplicates"] == 1
    tr, va, te, slog = split(out, 100, 200)
    rows = {(r.userId, r.movieId): r.rating for r in tr.collect()}
    assert rows == {(1, 1): 4.0, (2, 1): 5.0}
    assert slog["conflicts_removed"] == 1


def test_cutoff_ties_stay_together(spark):
    ts = [1, 2, 3, 7, 7, 7, 7, 8, 9, 10]
    df = make(spark, [(i + 1, 1, 4.0, t) for i, t in enumerate(ts)])
    c1, c2 = compute_cutoffs(df)
    tr, va, te, _ = split(df, c1, c2)
    sets = [set(r.timestamp for r in d.collect()) for d in (tr, va, te)]
    assert not (sets[0] & sets[1]) and not (sets[1] & sets[2]) and not (sets[0] & sets[2])
    assert 7 in sets[0] | sets[1] | sets[2]


def test_splits_partition_and_order(spark):
    df = make(spark, [(u, m, 4.0, u * 100 + m) for u in range(1, 21) for m in range(1, 6)])
    c1, c2 = compute_cutoffs(df)
    tr, va, te, _ = split(df, c1, c2)
    assert tr.count() + va.count() + te.count() == 100
    assert tr.agg({"timestamp": "max"}).first()[0] < c1 <= va.agg({"timestamp": "min"}).first()[0]
    assert va.agg({"timestamp": "max"}).first()[0] < c2 <= te.agg({"timestamp": "min"}).first()[0]
    assert 65 <= tr.count() <= 75
