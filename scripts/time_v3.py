"""Measure SAPR component costs on the test phase (cached models; no Spark needed) -> results/v3/timing.json."""
import json
import time

import numpy as np

from sapr import config as C
from sapr.v3 import build_phase, members, run_lists, test_seeds

if __name__ == "__main__":
    sel = json.loads((C.RESULTS / "v3" / "val" / "selected.json").read_text())
    pd_ = build_phase("test")
    seeds = test_seeds(0)[0]
    F1, F2 = members(None, "test", "v1", seeds), members(None, "test", "v2", seeds)
    from sapr.v3 import make_pools
    out = {"n_users": int(len(pd_.users))}
    for tag, m in (("single", 1), ("consensus", 3)):
        t0 = time.perf_counter()
        pools = make_pools(pd_, F1[:m], F2[:m])
        out[f"candidates_{tag}_ms_per_user"] = 1000 * (time.perf_counter() - t0) / (len(pd_.users) + pools.v1_mask.sum())
    for name, lam, eta in (("cp", sel["cp_cons_lam"], 0.0), ("sapr", sel["sapr_lam"], sel["sapr_eta"])):
        t0 = time.perf_counter()
        run_lists(pd_, pools, lam, eta)
        out[f"rerank_{name}_ms_per_user"] = 1000 * (time.perf_counter() - t0) / (len(pd_.users) + pools.v1_mask.sum())
    out["note"] = "per user-list (v1 lists of returning users + v2 lists of all users); M=100 candidates, K=10"
    (C.RESULTS / "v3" / "timing.json").write_text(json.dumps(out, indent=2))
    print(out)
