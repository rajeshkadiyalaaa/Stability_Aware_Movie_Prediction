"""Run Spark preparation on the full MovieLens 25M ratings file."""
import json
import time

from sapr.config import DATA_PROC, DATA_RAW
from sapr.prep import run_prep
from sapr.spark import get_spark

if __name__ == "__main__":
    spark = get_spark("prep")
    t0 = time.perf_counter()
    log = run_prep(spark, DATA_RAW, DATA_PROC)
    log["wall_seconds"] = time.perf_counter() - t0
    (DATA_PROC / "prep_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
