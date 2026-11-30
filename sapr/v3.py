"""SAPR orchestration: phase data (v1 -> v2 model update), ALS members, lists, selection, validation, test (spec §5-8)."""
import json
import pickle
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from sapr import config as C
from sapr.candidates import Factors
from sapr.popgroups import group_of, interaction_groups, user_profiles
from sapr.sapr_rerank import sapr_rerank
from sapr.stable import stable_lists
from sapr.v3_metrics import retrain_jaccard, user_metrics

V3 = "v3"
RANK, REG = 40, 0.1
LAMS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0)
ETAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)
VAL_SEEDS = ([0, 1, 2], [5, 6, 7])
EARLY_Q = 0.90
CACHE = {"train": "factors_full_imp_r40_reg0.1_s{}.npz", "trainval": "factors_v2tv_r40_reg0.1_s{}.npz",
         "early": "factors_v3early_r40_reg0.1_s{}.npz"}


# ---------------------------------------------------------------- data

def _load(name: str, cols=("userId", "movieId", "rating", "timestamp")) -> pd.DataFrame:
    return ds.dataset(str(C.DATA_PROC / f"{name}.parquet")).to_table(columns=list(cols)).to_pandas()


def early_cutoff() -> int:
    """Exact nearest-rank 90th percentile of training timestamps (k = ceil(0.9 N))."""
    t = _load("train", ("timestamp",)).timestamp.to_numpy()
    k = int(np.ceil(EARLY_Q * len(t)))
    return int(np.partition(t, k - 1)[k - 1])


def phase_versions(phase: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int | None]:
    train = _load("train")
    if phase == "val":
        c = early_cutoff()
        return train[train.timestamp <= c], train, _load("val"), c
    if phase == "test":
        val = _load("val")
        return train, pd.concat([train, val], ignore_index=True), _load("test"), None
    raise ValueError(phase)


@dataclass
class PhaseData:
    phase: str
    early_cutoff: int | None
    users: np.ndarray
    rel: dict
    n_pos2: np.ndarray
    P2: np.ndarray
    groups2: pd.Series
    excl2: dict
    catalogue2: np.ndarray
    v1_users: np.ndarray       # bool mask aligned to users
    n_pos1: np.ndarray
    P1: np.ndarray
    groups1: pd.Series
    excl1: dict
    catalogue1: np.ndarray


def _rated(df: pd.DataFrame, users: np.ndarray) -> dict:
    d = df[df.userId.isin(users)]
    return {int(u): np.sort(g.movieId.to_numpy(np.int64)) for u, g in d.groupby("userId")}


def build_phase(phase: str) -> PhaseData:
    path = C.DATA_PROC / f"v3_phase_{phase}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    v1, v2, held, cut = phase_versions(phase)
    catalogue2 = np.sort(v2.movieId.unique())
    n_rat = v2.groupby("userId").size()
    hp = held[(held.rating >= C.POS_THRESHOLD) & held.movieId.isin(catalogue2)][["userId", "movieId"]]
    seen = v2[["userId", "movieId"]].assign(_s=1)
    hp = hp.merge(seen, on=["userId", "movieId"], how="left")
    hp = hp[hp._s.isna()].drop(columns="_s").drop_duplicates()
    hp = hp[hp.userId.map(n_rat).fillna(0) >= C.MIN_TRAIN_RATINGS]
    users = np.sort(hp.userId.unique()).astype(np.int64)
    rel = {int(u): np.sort(g.movieId.to_numpy(np.int64)) for u, g in hp.groupby("userId")}
    groups2 = interaction_groups(v2.groupby("movieId").size())
    groups1 = interaction_groups(v1.groupby("movieId").size())
    P2, n2 = user_profiles(v2[v2.rating >= C.POS_THRESHOLD][["userId", "movieId"]], groups2, users)
    P1, n1 = user_profiles(v1[v1.rating >= C.POS_THRESHOLD][["userId", "movieId"]], groups1, users)
    v1_users = np.isin(users, v1.userId.unique())
    pdata = PhaseData(phase, cut, users, rel, n2, P2, groups2, _rated(v2, users), catalogue2, v1_users, n1, P1,
                      groups1, _rated(v1, users[v1_users]), np.sort(v1.movieId.unique()))
    path.write_bytes(pickle.dumps(pdata))
    return pdata


def _version_key(phase: str, version: str) -> str:
    return {("val", "v1"): "early", ("val", "v2"): "train", ("test", "v1"): "train",
            ("test", "v2"): "trainval"}[(phase, version)]


def members(spark, phase: str, version: str, seeds: list[int]) -> list[Factors]:
    key = _version_key(phase, version)
    out = []
    for s in seeds:
        path = C.DATA_PROC / CACHE[key].format(s)
        if not path.exists():
            from sapr.als import export_factors, train_als
            train = spark.read.parquet(str(C.DATA_PROC / "train.parquet"))
            if key == "early":
                df = train.filter(train.timestamp <= early_cutoff())
            elif key == "trainval":
                df = train.unionByName(spark.read.parquet(str(C.DATA_PROC / "val.parquet")))
            else:
                df = train
            t0 = time.perf_counter()
            export_factors(train_als(df, RANK, REG, s, implicit=True)).save(path)
            path.with_suffix(".json").write_text(json.dumps({"seconds": time.perf_counter() - t0}))
        out.append(Factors.load(path))
    return out


# ---------------------------------------------------------------- candidates and lists

@dataclass
class Pools:
    v1_mask: np.ndarray        # users (aligned to PhaseData.users) that have a v1 list
    items1: np.ndarray
    r1: np.ndarray
    g1: np.ndarray
    items2: np.ndarray
    r2: np.ndarray
    g2: np.ndarray


def make_pools(pd_: PhaseData, F1: list, F2: list) -> Pools:
    mask = pd_.v1_users.copy()
    for f in F1:
        mask &= np.isin(pd_.users, f.user_ids)
    u1 = pd_.users[mask]
    _, p1 = stable_lists(F1, u1, {}, np.ones(len(u1)), 10.0, pd_.catalogue1, pd_.excl1, M=C.M)
    _, p2 = stable_lists(F2, pd_.users, {}, np.ones(len(pd_.users)), 10.0, pd_.catalogue2, pd_.excl2, M=C.M)
    return Pools(mask, p1.items, p1.r_norm, group_of(p1.items.ravel(), pd_.groups1).reshape(p1.items.shape),
                 p2.items, p2.r_norm, group_of(p2.items.ravel(), pd_.groups2).reshape(p2.items.shape))


def run_lists(pd_: PhaseData, pools: Pools, lam: float, eta: float) -> tuple[np.ndarray, np.ndarray]:
    """v1 lists (same method, eta = 0, v1 groups/profiles) and v2 lists anchored to them."""
    m = pools.v1_mask
    L1 = sapr_rerank(pools.items1, pools.r1, pools.g1, pd_.P1[m], pd_.n_pos1[m] >= C.MIN_POS, None, lam, 0.0, C.K)
    prev = np.full((len(pd_.users), C.K), -1, dtype=np.int64)
    prev[m] = L1
    L2 = sapr_rerank(pools.items2, pools.r2, pools.g2, pd_.P2, pd_.n_pos2 >= C.MIN_POS, prev, lam, eta, C.K)
    return prev, L2


def metrics_for(pd_: PhaseData, pools: Pools, prev: np.ndarray, L2: np.ndarray) -> pd.DataFrame:
    return user_metrics(pd_.users, L2, pd_.rel, pd_.P2, pd_.n_pos2, pd_.groups2, prev, pools.v1_mask)


# ---------------------------------------------------------------- selection rules (spec §6.4)

def select_cp(grid: pd.DataFrame) -> float:
    base = grid[grid.lam == 0].ndcg.iloc[0]
    ok = grid[grid.ndcg >= 0.98 * base - 1e-12]
    return float(ok.sort_values(["miscal", "lam"]).iloc[0].lam)


def select_continuity(grid: pd.DataFrame, ndcg_b1: float) -> float:
    ok = grid[grid.ndcg >= 0.97 * ndcg_b1 - 1e-12]
    return float(ok.sort_values(["upd_jaccard", "eta"], ascending=[False, True]).iloc[0].eta)


def select_sapr(grid: pd.DataFrame, ndcg_b1: float, miscal_b1: float) -> dict:
    floor = grid[grid.ndcg >= 0.97 * ndcg_b1 - 1e-12]
    ok = floor[floor.miscal <= 0.6 * miscal_b1 + 1e-12]
    fallback = ok.empty
    pick = (floor if fallback else ok).sort_values(["upd_jaccard", "eta", "lam"], ascending=[False, True, True]).iloc[0]
    return dict(lam=float(pick.lam), eta=float(pick.eta), fallback=bool(fallback))


# ---------------------------------------------------------------- validation stage

def _summ(dfa: pd.DataFrame, dfb: pd.DataFrame, rj: np.ndarray) -> dict:
    both = pd.concat([dfa, dfb])
    return dict(ndcg=both.ndcg.mean(), recall=both.recall.mean(), miscal=both.miscal.mean(),
                upd_jaccard=both.upd_jaccard.mean(), upd_rbo=both.upd_rbo.mean(),
                churn_unnec=both.churn_unnec.mean(), churn_useful=both.churn_useful.mean(),
                cal_stab=both.cal_stab.mean(), retrain_jaccard=float(np.mean(rj)),
                H=both["H"].mean(), M=both["M"].mean(), T=both["T"].mean())


def run_v3_val(spark, log=print) -> dict:
    out = C.RESULTS / V3 / "val"
    out.mkdir(parents=True, exist_ok=True)
    pd_ = build_phase("val")
    log(f"val users {len(pd_.users)}, returning {int(pd_.v1_users.sum())}, early cutoff {pd_.early_cutoff}")
    pools = {}
    for run, seeds in zip("AB", VAL_SEEDS):
        F1, F2 = members(spark, "val", "v1", seeds), members(spark, "val", "v2", seeds)
        pools[("cons", run)] = make_pools(pd_, F1, F2)
        pools[("single", run)] = make_pools(pd_, F1[:1], F2[:1])
        log(f"pools ready for run {run}")
    rows = []
    for cand, lams, etas in (("cons", LAMS, ETAS), ("single", LAMS, (0.0,))):
        for lam in lams:
            for eta in etas:
                res = {run: run_lists(pd_, pools[(cand, run)], lam, eta) for run in "AB"}
                ma = metrics_for(pd_, pools[(cand, "A")], *res["A"])
                mb = metrics_for(pd_, pools[(cand, "B")], *res["B"])
                rows.append(dict(cand=cand, lam=lam, eta=eta,
                                 **_summ(ma, mb, retrain_jaccard(res["A"][1], res["B"][1]))))
                r = rows[-1]
                log(f"{cand} lam={lam} eta={eta}: ndcg={r['ndcg']:.4f} miscal={r['miscal']:.4f} "
                    f"upd={r['upd_jaccard']:.4f} retrain={r['retrain_jaccard']:.4f}")
    grid = pd.DataFrame(rows)
    gc, gs = grid[grid.cand == "cons"], grid[grid.cand == "single"]
    gc.to_csv(out / "grid_cons.csv", index=False)
    gs.to_csv(out / "grid_single.csv", index=False)
    b1 = gc[(gc.lam == 0) & (gc.eta == 0)].iloc[0]
    sap = select_sapr(gc, b1.ndcg, b1.miscal)
    sel = dict(cp_single_lam=select_cp(gs), cp_cons_lam=select_cp(gc[gc.eta == 0]),
               cont_eta=select_continuity(gc[gc.lam == 0], b1.ndcg), sapr_lam=sap["lam"], sapr_eta=sap["eta"],
               sapr_fallback=sap["fallback"], early_cutoff=pd_.early_cutoff, n_users=int(len(pd_.users)),
               n_returning=int(pools[("cons", "A")].v1_mask.sum()), val_seeds=VAL_SEEDS,
               b1_ndcg=float(b1.ndcg), b1_miscal=float(b1.miscal))
    (out / "selected.json").write_text(json.dumps(sel, indent=2))
    log(f"selected: {sel}")
    return sel


# ---------------------------------------------------------------- frozen test stage (spec §8)

METHODS = ("B0", "B1", "B2", "B3", "B4", "SAPR", "A1")
COMPARISONS = (("SAPR-B1", "SAPR", "B1"), ("SAPR-B3", "SAPR", "B3"), ("SAPR-B4", "SAPR", "B4"),
               ("SAPR-A1", "SAPR", "A1"), ("B3-B1", "B3", "B1"))
CI_METRICS = ("ndcg", "miscal", "upd_jaccard", "retrain_jaccard")


def method_settings(sel: dict) -> dict:
    """method -> (candidates, lam, eta)."""
    return {"B0": ("single", 0.0, 0.0), "B1": ("cons", 0.0, 0.0), "B2": ("single", sel["cp_single_lam"], 0.0),
            "B3": ("cons", sel["cp_cons_lam"], 0.0), "B4": ("cons", 0.0, sel["cont_eta"]),
            "SAPR": ("cons", sel["sapr_lam"], sel["sapr_eta"]), "A1": ("single", sel["sapr_lam"], sel["sapr_eta"])}


def test_seeds(repeat: int) -> tuple[list[int], list[int]]:
    return [10 * repeat + i for i in range(3)], [10 * repeat + 5 + i for i in range(3)]


def run_v3_test(spark, repeat: int, log=print) -> None:
    sel_path = C.RESULTS / V3 / "val" / "selected.json"
    if not sel_path.exists():
        raise FileNotFoundError(f"{sel_path} missing: run and commit the validation stage first")
    sel = json.loads(sel_path.read_text())
    out = C.RESULTS / V3 / "test" / f"repeat{repeat}"
    out.mkdir(parents=True, exist_ok=True)
    pd_ = build_phase("test")
    log(f"test repeat {repeat}: users {len(pd_.users)}, returning {int(pd_.v1_users.sum())}")
    pools = {}
    for run, seeds in zip("AB", test_seeds(repeat)):
        F1, F2 = members(spark, "test", "v1", seeds), members(spark, "test", "v2", seeds)
        pools[("cons", run)] = make_pools(pd_, F1, F2)
        pools[("single", run)] = make_pools(pd_, F1[:1], F2[:1])
    frames, summary = [], []
    for method, (cand, lam, eta) in method_settings(sel).items():
        res = {run: run_lists(pd_, pools[(cand, run)], lam, eta) for run in "AB"}
        rj = retrain_jaccard(res["A"][1], res["B"][1])
        for run in "AB":
            m = metrics_for(pd_, pools[(cand, run)], *res[run])
            frames.append(m.assign(method=method, run=run, repeat=repeat, retrain_jaccard=rj))
        both = pd.concat(frames[-2:])
        cov = len(np.unique(res["A"][1][res["A"][1] >= 0])) / len(pd_.catalogue2)
        summary.append(dict(method=method, cand=cand, lam=lam, eta=eta, coverage=cov,
                            **{k: both[k].mean() for k in ("ndcg", "recall", "miscal", "H", "M", "T", "upd_jaccard",
                                                           "upd_rbo", "churn_unnec", "churn_useful", "cal_stab",
                                                           "retrain_jaccard")}))
        s = summary[-1]
        log(f"repeat {repeat} {method}: ndcg={s['ndcg']:.4f} miscal={s['miscal']:.4f} upd={s['upd_jaccard']:.4f} "
            f"retrain={s['retrain_jaccard']:.4f}")
    pd.concat(frames, ignore_index=True).to_parquet(out / "per_user.parquet", index=False)
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)


def significant(ci: tuple[float, float, float], repeat_means: list[float]) -> bool:
    mean, lo, hi = ci
    if not (lo > 0 or hi < 0):
        return False
    return all(np.sign(m) == np.sign(mean) for m in repeat_means)


def ci_table(pu: pd.DataFrame, comparisons=COMPARISONS) -> pd.DataFrame:
    """Per-user deltas (runs averaged) averaged over repeats -> paired bootstrap CI + per-repeat means."""
    from sapr.stats import paired_bootstrap_ci
    rows = []
    per = pu.groupby(["method", "userId", "repeat"])[list(CI_METRICS)].mean().reset_index()
    repeats = sorted(per["repeat"].unique())
    for name, a, b in comparisons:
        A = per[per.method == a].set_index(["userId", "repeat"])
        B = per[per.method == b].set_index(["userId", "repeat"])
        for metric in CI_METRICS:
            d = (A[metric] - B[metric]).dropna().rename("d").reset_index()
            rep = [float(d[d["repeat"] == r].d.mean()) for r in repeats]
            du = d.groupby("userId").d.mean().to_numpy()
            ci = paired_bootstrap_ci(du, C.N_BOOT, 0)
            row = dict(comparison=name, a=a, b=b, metric=metric, n=len(du), mean=ci[0], lo=ci[1], hi=ci[2],
                       significant=significant(ci, rep))
            row.update({f"r{r}": m for r, m in zip(repeats, rep)})
            rows.append(row)
    return pd.DataFrame(rows)


def combine_v3(log=print) -> None:
    base = C.RESULTS / V3 / "test"
    reps = sorted(int(p.name[6:]) for p in base.glob("repeat*"))
    pu = pd.concat([pd.read_parquet(base / f"repeat{r}" / "per_user.parquet") for r in reps], ignore_index=True)
    sm = pd.concat([pd.read_csv(base / f"repeat{r}" / "summary.csv") for r in reps], ignore_index=True)
    cols = [c for c in sm.columns if c not in ("method", "cand", "lam", "eta")]
    agg = sm.groupby("method")[cols].agg(["mean", "min", "max"])
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.reindex(list(METHODS)).reset_index().to_csv(base / "summary_all.csv", index=False)
    ci = ci_table(pu)
    ci.to_csv(base / "ci.csv", index=False)
    for r in ci.itertuples():
        log(f"{r.comparison} {r.metric}: {r.mean:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] sig={r.significant}")
