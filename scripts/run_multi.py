"""Several chained six-monthly updates and the score-blending baseline (sapr/multi.py).

Order (each stage resumes from its caches):
    python scripts/run_multi.py --stage fit --era val            # Spark: ALS members of the validation era
    python scripts/run_multi.py --stage val                      # grids and selection -> results/multi/val/selected.json
    (commit results/multi/protocol.md and selected.json before any test-era fit)
    python scripts/run_multi.py --stage fit --era test --repeat R   # R = 0, 1, 2
    python scripts/run_multi.py --stage test --repeat R
    python scripts/run_multi.py --stage combine
Addendum (results/multi/protocol_addendum.md, sapr/multi_add.py):
    python scripts/run_multi.py --stage add-val                  # CP-chi2 grid and matched picks
    (commit protocol_addendum.md and val/addendum/selected.json first)
    python scripts/run_multi.py --stage add-test --repeat R      # all methods, lists saved, reproduction check
    python scripts/run_multi.py --stage add-duor --repeat R      # DUoR (parameter-free), amendment of the addendum
    python scripts/run_multi.py --stage add-combine
"""
import argparse

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fit", "era", "val", "test", "combine", "add-val", "add-test", "add-duor", "add-combine"], required=True)
    ap.add_argument("--era", choices=["val", "test"], default="val")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--max-users", type=int, default=None, help="validation smoke test on a user sample")
    args = ap.parse_args()
    log = lambda m: print(m, flush=True)  # noqa: E731
    from sapr import multi
    if args.stage == "fit":
        if args.era == "test" and not (multi.OUT / "val" / "selected.json").exists():
            raise SystemExit("validation selection missing: run --stage val and commit it before test-era fits")
        from sapr.spark import get_spark
        multi.fit_era(get_spark(f"multi-fit-{args.era}-{args.repeat}"), args.era, args.repeat, log)
    elif args.stage == "era":
        multi.build_era(args.era, log=log)
    elif args.stage == "val":
        multi.run_val(log, args.max_users)
    elif args.stage == "test":
        multi.run_test(args.repeat, log)
    elif args.stage == "combine":
        multi.combine(log)
    else:
        from sapr import multi_add
        {"add-val": multi_add.run_val, "add-combine": multi_add.combine,
         "add-duor": lambda log: multi_add.run_test_duor(args.repeat, log)}.get(
            args.stage, lambda log: multi_add.run_test(args.repeat, log))(log)
