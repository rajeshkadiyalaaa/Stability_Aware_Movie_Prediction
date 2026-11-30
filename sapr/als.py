"""Explicit-feedback ALS in PySpark and factor export to NumPy (§5.4)."""
import numpy as np
from pyspark.ml.recommendation import ALS, ALSModel
from pyspark.sql import DataFrame

from sapr.candidates import Factors
from sapr.config import ALS_ITERS


def train_als(train_df: DataFrame, rank: int, reg: float, seed: int, implicit: bool = False) -> ALSModel:
    """Explicit MF is the primary base model; implicit=True is the supplementary robustness model."""
    als = ALS(
        rank=rank, regParam=reg, maxIter=ALS_ITERS, seed=seed,
        userCol="userId", itemCol="movieId", ratingCol="rating",
        implicitPrefs=implicit, nonnegative=False, coldStartStrategy="drop",
        checkpointInterval=5,
    )
    return als.fit(train_df.select("userId", "movieId", "rating"))


def _to_numpy(df) -> tuple[np.ndarray, np.ndarray]:
    pdf = df.orderBy("id").toPandas()
    return pdf["id"].to_numpy(dtype=np.int64), np.stack(pdf["features"].to_numpy()).astype(np.float32)


def export_factors(model: ALSModel) -> Factors:
    user_ids, U = _to_numpy(model.userFactors)
    item_ids, V = _to_numpy(model.itemFactors)
    return Factors(user_ids, U, item_ids, V)
