"""Spark preparation: read, validate, deduplicate and split ratings chronologically (§5.3)."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, LongType, StructField, StructType

from sapr.config import CUTOFF_Q

RATING_SCHEMA = StructType([
    StructField("userId", IntegerType(), True),
    StructField("movieId", IntegerType(), True),
    StructField("rating", DoubleType(), True),
    StructField("timestamp", LongType(), True),
])


def read_ratings(spark: SparkSession, path) -> DataFrame:
    return spark.read.csv(str(path), header=True, schema=RATING_SCHEMA, mode="PERMISSIVE")


def validate(df: DataFrame) -> tuple[DataFrame, dict]:
    """Drop null/non-positive IDs, missing timestamps and ratings outside {0.5, 1.0, ..., 5.0}."""
    n_in = df.count()
    valid = (
        F.col("userId").isNotNull() & (F.col("userId") > 0)
        & F.col("movieId").isNotNull() & (F.col("movieId") > 0)
        & F.col("timestamp").isNotNull()
        & F.col("rating").isNotNull() & F.col("rating").between(0.5, 5.0)
        & ((F.col("rating") * 2) == F.floor(F.col("rating") * 2))
    )
    out = df.filter(valid)
    n_out = out.count()
    return out, {"input_rows": n_in, "rejected": n_in - n_out, "valid_rows": n_out}


def dedupe(df: DataFrame) -> tuple[DataFrame, dict]:
    """Remove exact duplicate rows; conflicting repeats are resolved per split in split()."""
    n_in = df.count()
    out = df.dropDuplicates()
    n_out = out.count()
    return out, {"exact_duplicates": n_in - n_out}


def _kth_timestamp(df: DataFrame, k: int) -> int:
    """Exact k-th smallest timestamp (1-based) via a day histogram, then the one day's seconds."""
    days = (
        df.groupBy((F.col("timestamp") / 86400).cast("long").alias("day")).count()
        .orderBy("day").toPandas()
    )
    cum = days["count"].cumsum().to_numpy()
    i = int(np.searchsorted(cum, k))
    before = int(cum[i - 1]) if i > 0 else 0
    day = int(days["day"].iloc[i])
    secs = (
        df.filter((F.col("timestamp") / 86400).cast("long") == day)
        .groupBy("timestamp").count().orderBy("timestamp").toPandas()
    )
    j = int(np.searchsorted(secs["count"].cumsum().to_numpy(), k - before))
    return int(secs["timestamp"].iloc[j])


def compute_cutoffs(df: DataFrame) -> tuple[int, int]:
    """Exact nearest-rank 70th and 85th percentile timestamps (k = ceil(q * N))."""
    n = df.count()
    c1, c2 = (_kth_timestamp(df, int(np.ceil(q * n))) for q in CUTOFF_Q)
    return c1, c2


def split(df: DataFrame, c1: int, c2: int) -> tuple[DataFrame, DataFrame, DataFrame, dict]:
    """train: ts < c1, val: c1 <= ts < c2, test: ts >= c2. Equal timestamps share a split.

    A repeated (user, movie) pair within one split keeps only its latest record, so no
    future record is consulted when building an earlier split.
    """
    tagged = df.withColumn(
        "split", F.when(F.col("timestamp") < c1, 0).when(F.col("timestamp") < c2, 1).otherwise(2)
    )
    w = Window.partitionBy("userId", "movieId", "split").orderBy(F.desc("timestamp"), F.desc("rating"))
    latest = tagged.withColumn("_rn", F.row_number().over(w))
    kept = latest.filter(F.col("_rn") == 1).drop("_rn")
    n_before, n_after = tagged.count(), kept.count()
    parts = [kept.filter(F.col("split") == s).drop("split") for s in (0, 1, 2)]
    return parts[0], parts[1], parts[2], {"conflicts_removed": n_before - n_after}


def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def run_prep(spark: SparkSession, raw_dir, out_dir) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = read_ratings(spark, Path(raw_dir) / "ratings.csv")
    df, vlog = validate(df)
    df, dlog = dedupe(df)
    c1, c2 = compute_cutoffs(df)
    train, val, test, slog = split(df, c1, c2)
    counts = {}
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.write.mode("overwrite").parquet(str(out_dir / f"{name}.parquet"))
        p = spark.read.parquet(str(out_dir / f"{name}.parquet"))
        counts[name] = {
            "ratings": p.count(),
            "users": p.select("userId").distinct().count(),
            "movies": p.select("movieId").distinct().count(),
        }
    total = sum(c["ratings"] for c in counts.values())
    log = {
        **vlog, **dlog, **slog,
        "cutoff1": c1, "cutoff1_utc": _iso(c1), "cutoff2": c2, "cutoff2_utc": _iso(c2),
        "counts": counts,
        "shares": {k: v["ratings"] / total for k, v in counts.items()},
    }
    (out_dir / "prep_log.json").write_text(json.dumps(log, indent=2))
    return log
