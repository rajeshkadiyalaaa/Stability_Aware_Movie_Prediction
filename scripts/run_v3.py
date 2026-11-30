"""SAPR (v3) pipeline: validation grid and selection, frozen test repeats, combination."""
import argparse

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test", "combine"], required=True)
    ap.add_argument("--repeat", type=int, default=0)
    args = ap.parse_args()
    log = lambda m: print(m, flush=True)  # noqa: E731
    from sapr import v3
    if args.stage == "combine":
        v3.combine_v3(log)
    else:
        from sapr.spark import get_spark
        spark = get_spark(f"v3-{args.stage}-{args.repeat}")
        if args.stage == "val":
            v3.run_v3_val(spark, log)
        else:
            v3.run_v3_test(spark, args.repeat, log)
