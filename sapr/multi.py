"""Several chained chronological model updates and a score-blending baseline (guide's revision, 2026-11-23).

Time grid: T_j = C2 + j * STEP, with STEP = six months and C2 the validation/test boundary of the original split.
A model "at T_j" is three implicit-ALS members trained on every rating with timestamp < T_j (the same strict rule as
the original split). The update to model j is evaluated on the ratings in [T_j, T_{j+1}).

    validation era: models j = -6 .. -1, updates j = -5 .. -1 (the last window ends at C2)
    test era:       models j = -1 .. 4,  updates j =  0 .. 4 (the last window ends at C2 + 30 months)

Chaining: at every update a method's previous list is its own list from model j-1. The first model of an era gives the
chain start with the method's lambda and no update-aware term (eta = 0, alpha = 0), so every method starts from CP.
Lists are built at each model for every era user that model knows and who is evaluated at that update or a later one.

Methods (candidates, lambda, eta, alpha): B0 single ALS; B1 consensus; B2 CP on single; B3 CP on consensus; B4
continuity only; B5 score blending, (1 - alpha) * updated + alpha * old consensus score before CP (movies or users
the old model does not know keep the updated score); SAPR; A1 SAPR on a single model; SAPR98 and B5_98 the SAPR and
blending picks at the stricter 98% accuracy floor. The original single-update study (sapr/v3.py, results/v3) is left
untouched.
"""
import json
import pickle
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from sapr import config as C
from sapr.candidates import Factors, _normalise
from sapr.popgroups import group_of, interaction_groups, user_profiles
from sapr.sapr_rerank import sapr_rerank
from sapr.stable import _topk_rows, zscore_rows
from sapr.v3_metrics import retrain_jaccard, user_metrics

TAG = "multi"
RANK, REG = 40, 0.1                       # same ALS settings as the original study
C2 = json.loads((C.RESULTS / "prep_log.json").read_text())["cutoff2"]
STEP = int(6 * 30.4375 * 86400)            # six months in seconds
ERAS = {"val": (-6, -1), "test": (-1, 4)}  # first and last model index of each era
LAMS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0)
ETAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
VAL_SEEDS = ([0, 1, 2], [5, 6, 7])
FLOOR, FLOOR_STRICT, CAL_CUT = 0.97, 0.98, 0.6
RECENT_MONTHS = 24                         # freshness: movies first rated in the 24 months before the update
RUNS = "AB"
OUT = C.RESULTS / TAG
CACHE = C.DATA_PROC / TAG
METRICS = ("ndcg", "recall", "miscal", "H", "M", "T", "upd_jaccard", "upd_rbo", "churn_unnec", "churn_useful",
           "cal_stab", "recent_share", "retrain_jaccard")


def T(j: int) -> int:
    return C2 + j * STEP


def test_seeds(repeat: int) -> tuple[list[int], list[int]]:
    return [10 * repeat + i for i in range(3)], [10 * repeat + 5 + i for i in range(3)]


def era_seeds(era: str, repeat: int = 0) -> tuple[list[int], list[int]]:
    return VAL_SEEDS if era.startswith("val") else test_seeds(repeat)


def utc(t: int) -> str:
    return pd.to_datetime(t, unit="s", utc=True).strftime("%Y-%m-%d")


# ---------------------------------------------------------------- ALS members (Spark stage)

def factor_path(j: int, seed: int):
    if T(j) == C2:  # the original study's training + validation models are exactly the models at C2
        legacy = C.DATA_PROC / f"factors_v2tv_r{RANK}_reg{REG}_s{seed}.npz"
        if legacy.exists():
            return legacy
    return CACHE / f"factors_t{T(j)}_s{seed}.npz"


def fit_era(spark, era: str, repeat: int = 0, log=print) -> None:
    from sapr.als import export_factors, train_als
    CACHE.mkdir(parents=True, exist_ok=True)
    lo, hi = ERAS[era]
    seeds = sum(era_seeds(era, repeat), [])
    allr = None
    for j in range(lo, hi + 1):
        for s in seeds:
            path = factor_path(j, s)
            if path.exists():
                continue
            if allr is None:
                allr = spark.read.parquet(*(str(C.DATA_PROC / f"{n}.parquet") for n in ("train", "val", "test")))
            t0 = time.perf_counter()
            export_factors(train_als(allr.filter(allr.timestamp < T(j)), RANK, REG, s, implicit=True)).save(path)
            sec = time.perf_counter() - t0
            path.with_suffix(".json").write_text(json.dumps({"seconds": sec, "cutoff": T(j), "seed": s}))
            log(f"fit {era} j={j} ({utc(T(j))}) seed={s}: {sec:.0f} s")


def members(j: int, seeds: list[int]) -> list[Factors]:
    return [Factors.load(factor_path(j, s)) for s in seeds]


# ---------------------------------------------------------------- era data (pandas stage)

def load_ratings() -> pd.DataFrame:
    cols = ["userId", "movieId", "rating", "timestamp"]
    df = pd.concat([ds.dataset(str(C.DATA_PROC / f"{n}.parquet")).to_table(columns=cols).to_pandas()
                    for n in ("train", "val", "test")], ignore_index=True)
    df = df.astype({"userId": np.int32, "movieId": np.int32, "rating": np.float32})
    return df.sort_values(["timestamp", "userId", "movieId"], kind="mergesort").reset_index(drop=True)


def _before(df: pd.DataFrame, t: int) -> int:
    """Number of rows with timestamp < t (df is sorted by time)."""
    return int(np.searchsorted(df.timestamp.to_numpy(), t, side="left"))


def eligible(df: pd.DataFrame, j: int) -> dict:
    """Users evaluated at the update to model j: >= 5 ratings before T_j and >= 1 positive, previously unrated
    catalogue movie in [T_j, T_{j+1}) (the original study's rule)."""
    a, b = _before(df, T(j)), _before(df, T(j + 1))
    hist, held = df.iloc[:a], df.iloc[a:b]
    cat = np.unique(hist.movieId.to_numpy())
    hp = held[(held.rating >= C.POS_THRESHOLD) & np.isin(held.movieId.to_numpy(), cat)][["userId", "movieId"]]
    hu = hist[hist.userId.isin(hp.userId.unique())]
    n_rat = hu.groupby("userId").size()
    hp = hp.merge(hu[["userId", "movieId"]].assign(_s=1), on=["userId", "movieId"], how="left")
    hp = hp[hp._s.isna()].drop(columns="_s").drop_duplicates()
    hp = hp[hp.userId.map(n_rat).fillna(0).to_numpy() >= C.MIN_TRAIN_RATINGS]
    return {int(u): np.sort(g.movieId.to_numpy(np.int64)) for u, g in hp.groupby("userId")}


@dataclass
class Step:
    j: int
    catalogue: np.ndarray
    groups: pd.Series
    known: np.ndarray            # bool over the era's users: present in the training data of model j
    need: np.ndarray             # known and evaluated at this update or a later one
    P: np.ndarray                # H/M/T profiles over the era's users
    n_pos: np.ndarray
    excl: dict
    elig: np.ndarray | None = None   # evaluated at the update to model j (None at the chain start)
    rel: dict = field(default_factory=dict)
    recent_movies: np.ndarray | None = None  # catalogue movies first rated in the RECENT_MONTHS before T_j


@dataclass
class Era:
    name: str
    users: np.ndarray
    steps: dict                  # j -> Step

    @property
    def models(self) -> list[int]:
        return sorted(self.steps)

    @property
    def updates(self) -> list[int]:
        return self.models[1:]


def build_era(name: str, df: pd.DataFrame | None = None, log=print) -> Era:
    path = CACHE / f"era_{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    df = load_ratings() if df is None else df
    lo, hi = ERAS[name]
    rels = {j: eligible(df, j) for j in range(lo + 1, hi + 1)}
    users = np.sort(np.unique(np.concatenate([np.fromiter(r, np.int64) for r in rels.values()])))
    last_eval = np.full(len(users), lo - 1)
    for j, r in rels.items():
        last_eval[np.isin(users, np.fromiter(r, np.int64))] = j
    first = df.groupby("movieId").timestamp.min()
    steps = {}
    for j in range(lo, hi + 1):
        hist = df.iloc[:_before(df, T(j))]
        catalogue = np.unique(hist.movieId.to_numpy()).astype(np.int64)
        groups = interaction_groups(hist.groupby("movieId").size())
        mine = hist[hist.userId.isin(users)]
        known = np.isin(users, mine.userId.unique())
        P, n_pos = user_profiles(mine[mine.rating >= C.POS_THRESHOLD][["userId", "movieId"]], groups, users)
        excl = {int(u): np.sort(g.movieId.to_numpy(np.int64)) for u, g in mine.groupby("userId")}
        st = Step(j, catalogue, groups, known, known & (last_eval >= j), P, n_pos, excl)
        st.recent_movies = catalogue[first.reindex(catalogue).to_numpy() >= T(j) - RECENT_MONTHS * 30.4375 * 86400]
        if j > lo:
            st.elig = np.isin(users, np.fromiter(rels[j], np.int64))
            st.rel = rels[j]
        steps[j] = st
        log(f"{name} model j={j} ({utc(T(j))}): {int(known.sum())} known users, "
            f"{0 if st.elig is None else int(st.elig.sum())} evaluated, {len(catalogue)} movies")
    era = Era(name, users, steps)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(era))
    return era


# ---------------------------------------------------------------- candidate pools

def _consensus(fs: list[Factors], users: np.ndarray, catalogue: np.ndarray) -> np.ndarray:
    """Mean of the members' per-user standardised scores over the catalogue; NaN where a member lacks the movie or
    the user (a model never lacks its own users or movies)."""
    total = np.zeros((len(users), len(catalogue)))
    for f in fs:
        ip = np.clip(np.searchsorted(f.item_ids, catalogue), 0, len(f.item_ids) - 1)
        up = np.clip(np.searchsorted(f.user_ids, users), 0, len(f.user_ids) - 1)
        z = zscore_rows(f.U[up].astype(np.float64) @ f.V.T.astype(np.float64))[:, ip]
        z[:, f.item_ids[ip] != catalogue] = np.nan
        z[f.user_ids[up] != users] = np.nan
        total += z
    return total / len(fs)


def make_pools(st: Step, users_idx: np.ndarray, users: np.ndarray, F_new: list[Factors],
               F_old: list[Factors] | None, alphas, batch: int = 512) -> dict:
    """alpha -> (items, r_norm, groups) for the given era users (rows in users_idx order). alpha = 0 is the plain
    consensus pool of the original study; alpha > 0 blends in the old model's consensus score where it exists."""
    U = users[users_idx]
    out = {a: (np.full((len(U), C.M), -1, np.int64), np.full((len(U), C.M), -np.inf)) for a in alphas}
    for s in range(0, len(U), batch):
        bu = U[s:s + batch]
        zn = _consensus(F_new, bu, st.catalogue)
        assert not np.isnan(zn).any(), "the updated model must know its own users and movies"
        zo = _consensus(F_old, bu, st.catalogue) if F_old is not None and any(a > 0 for a in alphas) else None
        ex_rows, ex_cols = [], []
        for r, u in enumerate(bu):
            ex = st.excl.get(int(u), np.empty(0, np.int64))
            p = np.clip(np.searchsorted(st.catalogue, ex), 0, len(st.catalogue) - 1)
            p = p[st.catalogue[p] == ex]
            ex_rows.append(np.full(len(p), r))
            ex_cols.append(p)
        ex_rows, ex_cols = np.concatenate(ex_rows), np.concatenate(ex_cols)
        for a in alphas:
            sc = zn if (a == 0 or zo is None) else np.where(np.isnan(zo), zn, (1 - a) * zn + a * zo)
            sc = sc.copy()
            sc[ex_rows, ex_cols] = -np.inf
            it, val = _topk_rows(sc, st.catalogue, C.M)
            out[a][0][s:s + batch] = it
            out[a][1][s:s + batch] = np.vstack([_normalise(row) for row in val])
    return {a: (it, r, group_of(it.ravel(), st.groups).reshape(it.shape)) for a, (it, r) in out.items()}


def pool_path(era: str, repeat: int, run: str, j: int, key: str):
    return CACHE / "pools" / f"{era}_r{repeat}_{run}_j{j}_{key}.npz"


def build_pools(era: Era, repeat: int, alphas, log=print) -> None:
    """Consensus pools for every alpha and single-model pools, for every model and run; cached on disk."""
    (CACHE / "pools").mkdir(parents=True, exist_ok=True)
    seeds = dict(zip(RUNS, era_seeds(era.name, repeat)))
    for run in RUNS:
        F_old = None
        for j in era.models:
            st = era.steps[j]
            idx = np.flatnonzero(st.need)
            F_new = members(j, seeds[run])
            first = j == era.models[0]
            todo = [a for a in ((0.0,) if first else [float(x) for x in alphas]) if not pool_path(era.name, repeat, run, j, f"a{a}").exists()]
            if todo:
                for a, (it, r, g) in make_pools(st, idx, era.users, F_new, F_old, todo).items():
                    np.savez(pool_path(era.name, repeat, run, j, f"a{a}"), idx=idx, items=it, r=r, g=g)
            if not pool_path(era.name, repeat, run, j, "single").exists():
                it, r, g = make_pools(st, idx, era.users, F_new[:1], None, (0.0,))[0.0]
                np.savez(pool_path(era.name, repeat, run, j, "single"), idx=idx, items=it, r=r, g=g)
            log(f"pools {era.name} r{repeat} run {run} j={j}: {len(idx)} users, alphas {todo}")
            F_old = F_new


def load_pool(era: str, repeat: int, run: str, j: int, key: str) -> tuple:
    z = np.load(pool_path(era, repeat, run, j, key))
    return z["idx"], z["items"], z["r"], z["g"]


# ---------------------------------------------------------------- chained lists and metrics

def run_chain(era: Era, repeat: int, run: str, cand: str, lam: float, eta: float, alpha: float, cache=None) -> dict:
    """j -> (n_users, K) lists of one method along the era's models (-1 rows for users without a list)."""
    lists, first = {}, era.models[0]
    for j in era.models:
        key = "single" if cand == "single" else f"a{0.0 if j == first else float(alpha)}"
        k = (run, j, key)
        pool = cache[k] if cache is not None and k in cache else load_pool(era.name, repeat, run, j, key)
        if cache is not None:
            cache[k] = pool
        idx, items, r, g = pool
        st = era.steps[j]
        e = 0.0 if j == first else eta
        prev = lists[j - 1][idx] if (e and j != first) else None
        L = sapr_rerank(items, r, g, st.P[idx], st.n_pos[idx] >= C.MIN_POS, prev, lam, e, C.K)
        full = np.full((len(era.users), C.K), -1, np.int64)
        full[idx] = L
        lists[j] = full
    return lists


def chain_metrics(era: Era, lists: dict) -> pd.DataFrame:
    """Per-user metrics at every update for both runs; lists = run -> j -> array."""
    frames = []
    for j in era.updates:
        st, prev_st = era.steps[j], era.steps[j - 1]
        e = np.flatnonzero(st.elig)
        users = era.users[e]
        rj = retrain_jaccard(lists["A"][j][e], lists["B"][j][e])
        for run in RUNS:
            L = lists[run][j][e]
            m = user_metrics(users, L, st.rel, st.P[e], st.n_pos[e], st.groups, lists[run][j - 1][e],
                             prev_st.known[e])
            valid = (L >= 0).sum(1)
            m["recent_share"] = np.isin(L, st.recent_movies).sum(1) / np.maximum(valid, 1)
            frames.append(m.assign(update=j, run=run, retrain_jaccard=rj))
    return pd.concat(frames, ignore_index=True)


def summarise(pu: pd.DataFrame) -> dict:
    """Update-weighted mean: each update's mean over users and both runs, then the mean over updates."""
    per = pu.groupby("update")[list(METRICS)].mean()
    return {k: float(per[k].mean()) for k in METRICS}


# ---------------------------------------------------------------- validation: grids and selection

def select_joint(grid: pd.DataFrame, param: str, ndcg_b1: float, miscal_b1: float, floor: float) -> dict:
    """SAPR / B5 rule: NDCG >= floor * B1 and miscalibration <= 0.6 * B1, then the highest update stability
    (ties: smaller param, then smaller lambda). Falls back to the accuracy floor alone if nothing passes both."""
    ok_acc = grid[grid.ndcg >= floor * ndcg_b1 - 1e-12]
    ok = ok_acc[ok_acc.miscal <= CAL_CUT * miscal_b1 + 1e-12]
    fallback = ok.empty
    pick = (ok_acc if fallback else ok).sort_values(["upd_jaccard", param, "lam"], ascending=[False, True, True]).iloc[0]
    return dict(lam=float(pick.lam), **{param: float(pick[param])}, fallback=bool(fallback))


def select_cp(grid: pd.DataFrame) -> float:
    base = grid[grid.lam == 0].ndcg.iloc[0]
    ok = grid[grid.ndcg >= FLOOR_STRICT * base - 1e-12]
    return float(ok.sort_values(["miscal", "lam"]).iloc[0].lam)


def select_continuity(grid: pd.DataFrame, ndcg_b1: float) -> float:
    ok = grid[grid.ndcg >= FLOOR * ndcg_b1 - 1e-12]
    return float(ok.sort_values(["upd_jaccard", "eta"], ascending=[False, True]).iloc[0].eta)


def run_val(log=print, max_users: int | None = None) -> dict:
    out = OUT / "val"
    out.mkdir(parents=True, exist_ok=True)
    era = build_era("val", log=log)
    if max_users:  # smoke test on a user sample (own pool cache, own output folder): never used for selection
        era = _subsample(era, max_users)
        out = OUT / "val_smoke"
        out.mkdir(parents=True, exist_ok=True)
    build_pools(era, 0, ALPHAS, log)
    rows, cache = [], {}
    plan = ([("single", lam, 0.0, 0.0) for lam in LAMS]
            + [("cons", lam, eta, 0.0) for lam in LAMS for eta in ETAS]
            + [("blend", lam, 0.0, a) for a in ALPHAS[1:] for lam in LAMS])
    for cand, lam, eta, a in plan:
        t0 = time.perf_counter()
        lists = {run: run_chain(era, 0, run, cand, lam, eta, a, cache) for run in RUNS}
        s = summarise(chain_metrics(era, lists))
        rows.append(dict(cand=cand, lam=lam, eta=eta, alpha=a, **s))
        log(f"{cand} lam={lam} eta={eta} alpha={a}: ndcg={s['ndcg']:.4f} miscal={s['miscal']:.4f} "
            f"upd={s['upd_jaccard']:.4f} retrain={s['retrain_jaccard']:.4f} recent={s['recent_share']:.3f} "
            f"({time.perf_counter() - t0:.0f} s)")
    grid = pd.DataFrame(rows)
    grid.to_csv(out / "grid.csv", index=False)
    gs, gc = grid[grid.cand == "single"], grid[grid.cand == "cons"]
    gb = pd.concat([gc[gc.eta == 0], grid[grid.cand == "blend"]])  # alpha = 0 is CP on the consensus
    b1 = gc[(gc.lam == 0) & (gc.eta == 0)].iloc[0]
    sap, sap98 = (select_joint(gc, "eta", b1.ndcg, b1.miscal, f) for f in (FLOOR, FLOOR_STRICT))
    bl, bl98 = (select_joint(gb, "alpha", b1.ndcg, b1.miscal, f) for f in (FLOOR, FLOOR_STRICT))
    sel = dict(cp_single_lam=select_cp(gs), cp_cons_lam=select_cp(gc[gc.eta == 0]),
               cont_eta=select_continuity(gc[gc.lam == 0], b1.ndcg),
               sapr_lam=sap["lam"], sapr_eta=sap["eta"], sapr_fallback=sap["fallback"],
               b5_lam=bl["lam"], b5_alpha=bl["alpha"], b5_fallback=bl["fallback"],
               sapr98_lam=sap98["lam"], sapr98_eta=sap98["eta"], sapr98_fallback=sap98["fallback"],
               b5_98_lam=bl98["lam"], b5_98_alpha=bl98["alpha"], b5_98_fallback=bl98["fallback"],
               b1_ndcg=float(b1.ndcg), b1_miscal=float(b1.miscal), b1_upd=float(b1.upd_jaccard),
               n_users=int(len(era.users)), updates=era.updates, cutoffs={j: utc(T(j)) for j in era.models},
               val_seeds=VAL_SEEDS, smoke=bool(max_users))
    (out / "selected.json").write_text(json.dumps(sel, indent=2))
    log(f"selected: {sel}")
    return sel


def _subsample(era: Era, n: int) -> Era:
    rng = np.random.default_rng(0)
    keep = np.zeros(len(era.users), bool)
    keep[rng.choice(len(era.users), min(n, len(era.users)), replace=False)] = True
    steps = {j: Step(st.j, st.catalogue, st.groups, st.known, st.need & keep, st.P, st.n_pos, st.excl,
                     None if st.elig is None else st.elig & keep, st.rel, st.recent_movies)
             for j, st in era.steps.items()}
    return Era(era.name + "_smoke", era.users, steps)


# ---------------------------------------------------------------- frozen test era

METHODS = ("B0", "B1", "B2", "B3", "B4", "B5", "SAPR", "A1", "SAPR98", "B5_98")
COMPARISONS = (("SAPR-B5", "SAPR", "B5"), ("SAPR-B1", "SAPR", "B1"), ("SAPR-B3", "SAPR", "B3"),
               ("SAPR-B4", "SAPR", "B4"), ("SAPR-A1", "SAPR", "A1"), ("B3-B1", "B3", "B1"), ("B5-B3", "B5", "B3"),
               ("SAPR98-B5_98", "SAPR98", "B5_98"))
CI_METRICS = ("ndcg", "miscal", "upd_jaccard", "retrain_jaccard", "recent_share")


def method_settings(sel: dict) -> dict:
    """method -> (candidates, lambda, eta, alpha)."""
    return {"B0": ("single", 0.0, 0.0, 0.0), "B1": ("cons", 0.0, 0.0, 0.0),
            "B2": ("single", sel["cp_single_lam"], 0.0, 0.0), "B3": ("cons", sel["cp_cons_lam"], 0.0, 0.0),
            "B4": ("cons", 0.0, sel["cont_eta"], 0.0), "B5": ("blend", sel["b5_lam"], 0.0, sel["b5_alpha"]),
            "SAPR": ("cons", sel["sapr_lam"], sel["sapr_eta"], 0.0),
            "A1": ("single", sel["sapr_lam"], sel["sapr_eta"], 0.0),
            "SAPR98": ("cons", sel["sapr98_lam"], sel["sapr98_eta"], 0.0),
            "B5_98": ("blend", sel["b5_98_lam"], 0.0, sel["b5_98_alpha"])}


def run_test(repeat: int, log=print) -> None:
    sel_path = OUT / "val" / "selected.json"
    if not sel_path.exists():
        raise FileNotFoundError(f"{sel_path} missing: run and commit the validation era first")
    sel = json.loads(sel_path.read_text())
    if sel.get("smoke"):
        raise ValueError("selected.json comes from a smoke test")
    out = OUT / "test" / f"repeat{repeat}"
    out.mkdir(parents=True, exist_ok=True)
    era = build_era("test", log=log)
    settings = method_settings(sel)
    build_pools(era, repeat, sorted({0.0} | {s[3] for s in settings.values()}), log)
    frames, cache = [], {}
    for method, (cand, lam, eta, a) in settings.items():
        lists = {run: run_chain(era, repeat, run, cand, lam, eta, a, cache) for run in RUNS}
        pu = chain_metrics(era, lists).assign(method=method, repeat=repeat)
        frames.append(pu)
        s = summarise(pu)
        log(f"test r{repeat} {method}: ndcg={s['ndcg']:.4f} miscal={s['miscal']:.4f} upd={s['upd_jaccard']:.4f} "
            f"retrain={s['retrain_jaccard']:.4f} recent={s['recent_share']:.3f}")
    pd.concat(frames, ignore_index=True).to_parquet(out / "per_user.parquet", index=False)


def ci_table(pu: pd.DataFrame) -> pd.DataFrame:
    """Per-user deltas (runs averaged) pooled over updates and repeats -> user-level paired bootstrap; significant if
    the CI excludes 0 and every repeat mean has the same sign; the number of updates with that sign is reported."""
    from sapr.stats import paired_bootstrap_ci
    per = pu.groupby(["method", "userId", "update", "repeat"])[list(CI_METRICS)].mean().reset_index()
    repeats, updates = sorted(per["repeat"].unique()), sorted(per["update"].unique())
    rows = []
    for name, a, b in COMPARISONS:
        A = per[per.method == a].set_index(["userId", "update", "repeat"])
        B = per[per.method == b].set_index(["userId", "update", "repeat"])
        for metric in CI_METRICS:
            d = (A[metric] - B[metric]).dropna().rename("d").reset_index()
            rep = [float(d[d["repeat"] == r].d.mean()) for r in repeats]
            upd = [float(d[d["update"] == u].d.mean()) for u in updates]
            du = d.groupby("userId").d.mean().to_numpy()
            mean, lo, hi = paired_bootstrap_ci(du, C.N_BOOT, 0)
            sig = (lo > 0 or hi < 0) and all(np.sign(m) == np.sign(mean) for m in rep)
            rows.append(dict(comparison=name, metric=metric, n_users=len(du), mean=mean, lo=lo, hi=hi,
                             significant=bool(sig), updates_same_sign=int(sum(np.sign(m) == np.sign(mean) for m in upd)),
                             **{f"r{r}": m for r, m in zip(repeats, rep)}, **{f"u{u}": m for u, m in zip(updates, upd)}))
    return pd.DataFrame(rows)


def combine(log=print) -> None:
    base = OUT / "test"
    reps = sorted(int(p.name[6:]) for p in base.glob("repeat*"))
    pu = pd.concat([pd.read_parquet(base / f"repeat{r}" / "per_user.parquet") for r in reps], ignore_index=True)
    per_update = pu.groupby(["method", "update"])[list(METRICS)].mean().reset_index()
    per_update.to_csv(base / "per_update.csv", index=False)
    summ = pd.DataFrame([dict(method=m, **summarise(pu[pu.method == m])) for m in METHODS])
    summ.to_csv(base / "summary_all.csv", index=False)
    ci = ci_table(pu)
    ci.to_csv(base / "ci.csv", index=False)
    for r in ci.itertuples():
        log(f"{r.comparison} {r.metric}: {r.mean:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}] sig={r.significant} "
            f"updates={r.updates_same_sign}/{per_update['update'].nunique()}")
