import numpy as np

from sapr.als import export_factors, train_als
from sapr.prep import RATING_SCHEMA


def test_train_and_export_shapes(spark):
    rng = np.random.default_rng(0)
    rows = [(int(u), int(m), float(rng.integers(1, 11) / 2), 1) for u in range(1, 31) for m in rng.choice(np.arange(1, 41), 10, replace=False)]
    df = spark.createDataFrame(rows, RATING_SCHEMA)
    f = export_factors(train_als(df, rank=4, reg=0.1, seed=0))
    assert f.U.shape == (30, 4) and f.U.dtype == np.float32
    assert np.all(np.diff(f.item_ids) > 0) and np.all(np.diff(f.user_ids) > 0)
    assert len(f.item_ids) == df.select("movieId").distinct().count()


def test_implicit_flag(spark):
    rows = [(u, m, 4.0, 1) for u in range(1, 11) for m in range(1, 8)]
    df = spark.createDataFrame(rows, RATING_SCHEMA)
    model = train_als(df, rank=3, reg=0.1, seed=0, implicit=True)
    assert model.rank == 3 and export_factors(model).V.shape == (7, 3)
