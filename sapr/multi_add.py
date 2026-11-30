"""Addendum to the chained-update study (results/multi/protocol_addendum.md, guide's second revision, 2026-11-23).

Adds, without changing sapr/multi.py or its committed outputs:
- CP-chi2: calibrated popularity re-ranking with the Chi-Square divergence of Yalcin (2025),
  score (1 - lam) * r(i) - lam * chi2(P~_u, q(L + {i})), P~ = 0.99 P + 0.01 / 3;
- matched-accuracy picks at the 97% and 98% floors (CP97, CONT98, CHI97, CHI98) and SAPR0, SAPR's no-continuity twin;
- DUoR, the parameter-free user-oriented re-ranker of Gulsoy et al. (2025), Algorithm 1;
- new-release metrics (release year from the MovieLens title), entry delay, kept-versus-added hit rates and a
  Chi-Square miscalibration metric next to the JS one.
The test stage reruns every committed method too, checks its per-user metrics against results/multi/test exactly,
and saves all lists under data/processed/multi/lists (not committed).
"""
import json
import time

import numpy as np
import pandas as pd

from sapr import config as C
from sapr import multi as MU
from sapr.stats import paired_bootstrap_ci

LAM_CHI = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
SMOOTH = 0.01
OUT_V, OUT_T = MU.OUT / "val" / "addendum", MU.OUT / "test_addendum"
LISTS = MU.CACHE / "lists"
G = 3


# ---------------------------------------------------------------- CP with the Chi-Square divergence (Yalcin, 2025)

def smooth(P: np.ndarray) -> np.ndarray:
    return (1 - SMOOTH) * P + SMOOTH / G


def chi2(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Chi-Square divergence of Yalcin (2025, Eq. 7), sum_c (p_c - q_c)^2 / p_c, over the last axis."""
    return ((p - q) ** 2 / p).sum(-1)


def chi_rerank(items, r_norm, groups, P, apply_cal, lam: float, K: int = 10) -> np.ndarray:
    """Greedy CP-chi2 list: at each step the candidate maximising (1 - lam) r(i) - lam chi2(P~, q(L + {i}))."""
    N = items.shape[0]
    out = np.full((N, K), -1, dtype=np.int64)
    eye = np.eye(G)
    Ps = smooth(P)
    for u in range(N):
        it, r, g = items[u], r_norm[u], groups[u]
        avail = (it >= 0) & np.isfinite(r)
        use = bool(lam) and bool(apply_cal[u])
        counts = np.zeros(G)
        for t in range(1, K + 1):
            if not avail.any():
                break
            if use:
                pen = chi2(Ps[u], (counts + eye) / t)            # one value per group of the added movie
                score = (1 - lam) * r - lam * pen[g]
            else:
                score = r.copy()
            score = np.where(avail, score, -np.inf)
            best = score.max()
            cand = np.flatnonzero(score == best)
            b = cand[np.argmin(it[cand])]
            out[u, t - 1] = it[b]
            avail[b] = False
            counts[g[b]] += 1
    return out


def run_chain_chi(era: MU.Era, repeat: int, run: str, lam: float, cache=None) -> dict:
    lists = {}
    for j in era.models:
        k = (run, j, "a0.0")
        pool = cache[k] if cache is not None and k in cache else MU.load_pool(era.name, repeat, run, j, "a0.0")
        if cache is not None:
            cache[k] = pool
        idx, items, r, g = pool
        st = era.steps[j]
        L = chi_rerank(items, r, g, st.P[idx], st.n_pos[idx] >= C.MIN_POS, lam, C.K)
        full = np.full((len(era.users), C.K), -1, np.int64)
        full[idx] = L
        lists[j] = full
    return lists


# ---------------------------------------------------------------- DUoR (Gulsoy, Yalcin, Tacli and Bilge, 2025)

def duor_rerank(items, r_norm, groups, pop_u, K: int = 10) -> np.ndarray:
    """Algorithm 1 of DUoR: the best candidate first; then, while the list's head share is above (below) the user's
    inclination Pop_u, the best remaining tail (head) candidate. The paper leaves two cases open; here the best
    remaining candidate of either group is taken when the head share equals Pop_u or the needed group is exhausted.
    Head = group 0 (the movies with the first 20% of ratings); tail = every other movie, as in the paper."""
    N = items.shape[0]
    out = np.full((N, K), -1, dtype=np.int64)
    for u in range(N):
        it, r, head = items[u], r_norm[u], groups[u] == 0
        avail = (it >= 0) & np.isfinite(r)
        n_head = 0
        for k in range(K):
            if not avail.any():
                break
            ok = avail
            if k > 0 and np.isfinite(pop_u[u]):
                share = n_head / k
                want = avail & (~head if share > pop_u[u] else head if share < pop_u[u] else avail)
                ok = want if want.any() else avail
            score = np.where(ok, r, -np.inf)
            cand = np.flatnonzero(score == score.max())
            b = cand[np.argmin(it[cand])]
            out[u, k] = it[b]
            avail[b] = False
            n_head += int(head[b])
    return out


def duor_inclination(era: MU.Era, log=print) -> dict:
    """j -> Pop_u over the era's users (Eq. 1 of DUoR): the head share of the movies a user rated above their own
    mean rating, on the ratings before T_j. Users whose ratings are all equal (no movie above the mean) use all
    their rated movies; users without ratings get NaN (DUoR then keeps the relevance order)."""
    path = MU.CACHE / f"duor_pop_{era.name}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    df = MU.load_ratings()
    df = df[df.userId.isin(era.users)]
    out = {}
    for j, st in era.steps.items():
        h = df[df.timestamp < MU.T(j)]
        mu = h.groupby("userId").rating.transform("mean")
        head = (MU.group_of(h.movieId.to_numpy(), st.groups) == 0).astype(np.float64)
        above = (h.rating > mu).to_numpy()
        t = pd.DataFrame(dict(userId=h.userId.to_numpy(), head=head, above=above))
        enjoyed = t[t.above].groupby("userId")["head"].mean()
        allr = t.groupby("userId")["head"].mean()
        pop = enjoyed.reindex(allr.index).fillna(allr)
        out[j] = pop.reindex(era.users).to_numpy()
        log(f"duor {era.name} j={j}: mean Pop_u {np.nanmean(out[j]):.3f}, "
            f"{int(allr.index.size - enjoyed.index.size)} users with no movie above their mean")
    pd.to_pickle(out, path)
    return out


def run_chain_duor(era: MU.Era, repeat: int, run: str, pop: dict, cache=None) -> dict:
    lists = {}
    for j in era.models:
        k = (run, j, "a0.0")
        pool = cache[k] if cache is not None and k in cache else MU.load_pool(era.name, repeat, run, j, "a0.0")
        if cache is not None:
            cache[k] = pool
        idx, items, r, g = pool
        full = np.full((len(era.users), C.K), -1, np.int64)
        full[idx] = duor_rerank(items, r, g, pop[j][idx], C.K)
        lists[j] = full
    return lists


def chain(era, repeat, run, spec, cache, pop=None):
    kind, cand, lam, eta, a = spec
    if kind == "chi":
        return run_chain_chi(era, repeat, run, lam, cache)
    if kind == "duor":
        return run_chain_duor(era, repeat, run, pop, cache)
    return MU.run_chain(era, repeat, run, cand, lam, eta, a, cache)


# ---------------------------------------------------------------- new releases and extra metrics

def release_years() -> pd.Series:
    m = pd.read_csv(C.DATA_RAW / "movies.csv")
    y = m.title.str.extract(r"\((\d{4})(?:[–-]\d{0,4})?\)\s*$")[0].astype(float)
    return pd.Series(y.to_numpy(), index=m.movieId.to_numpy())


def new_releases(era: MU.Era, years: pd.Series) -> dict:
    """j -> sorted catalogue movies released in the calendar year of T_j or the year before."""
    out = {}
    for j, st in era.steps.items():
        y0 = int(MU.utc(MU.T(j))[:4]) - 1
        yr = years.reindex(st.catalogue).to_numpy()
        out[j] = np.sort(st.catalogue[yr >= y0])
    return out


def metrics(era: MU.Era, lists: dict, newrel: dict) -> pd.DataFrame:
    """The committed per-user metrics plus miscal_chi and new_share, in the same row order."""
    base = MU.chain_metrics(era, lists)
    extra = []
    for j in era.updates:
        st = era.steps[j]
        e = np.flatnonzero(st.elig)
        Ps = smooth(st.P[e])
        for run in MU.RUNS:
            L = lists[run][j][e]
            valid = np.maximum((L >= 0).sum(1), 1)
            extra.append(pd.DataFrame(dict(userId=era.users[e], _P=list(Ps),
                                           new_share=np.isin(L, newrel[j]).sum(1) / valid)))
    extra = pd.concat(extra, ignore_index=True)
    assert (extra.userId.to_numpy() == base.userId.to_numpy()).all()
    q = base[["H", "M", "T"]].to_numpy()
    mc = chi2(np.vstack(extra._P.to_numpy()), q)
    base["miscal_chi"] = np.where(base.miscal.isna(), np.nan, mc)
    base["new_share"] = extra.new_share.to_numpy()
    return base


# ---------------------------------------------------------------- validation: CP-chi2 grid and matched picks

def run_val(log=print) -> dict:
    OUT_V.mkdir(parents=True, exist_ok=True)
    era = MU.build_era("val", log=log)
    rows, cache = [], {}
    for lam in (0.0,) + LAM_CHI:
        t0 = time.perf_counter()
        lists = {run: run_chain_chi(era, 0, run, lam, cache) for run in MU.RUNS}
        s = MU.summarise(MU.chain_metrics(era, lists))
        rows.append(dict(cand="chi", lam=lam, eta=0.0, alpha=0.0, **s))
        log(f"chi lam={lam}: ndcg={s['ndcg']:.4f} miscal={s['miscal']:.4f} upd={s['upd_jaccard']:.4f} "
            f"({time.perf_counter() - t0:.0f} s)")
    gchi = pd.DataFrame(rows)
    gchi.to_csv(OUT_V / "grid_chi.csv", index=False)
    g = pd.read_csv(MU.OUT / "val" / "grid.csv")
    sel0 = json.loads((MU.OUT / "val" / "selected.json").read_text())
    gc = g[g.cand == "cons"]
    b1 = gc[(gc.lam == 0) & (gc.eta == 0)].iloc[0]
    assert np.isclose(gchi[gchi.lam == 0].ndcg.iloc[0], b1.ndcg), "chi lam=0 must equal the consensus"

    def lowest_miscal(d, f):
        ok = d[d.ndcg >= f * b1.ndcg - 1e-12]
        return float(ok.sort_values(["miscal", "lam"]).iloc[0].lam)

    def top_stability(d, f):
        ok = d[d.ndcg >= f * b1.ndcg - 1e-12]
        return float(ok.sort_values(["upd_jaccard", "eta"], ascending=[False, True]).iloc[0].eta)

    sel = dict(cp97_lam=lowest_miscal(gc[gc.eta == 0], MU.FLOOR),
               cp98_lam=lowest_miscal(gc[gc.eta == 0], MU.FLOOR_STRICT),
               cont97_eta=top_stability(gc[gc.lam == 0], MU.FLOOR),
               cont98_eta=top_stability(gc[gc.lam == 0], MU.FLOOR_STRICT),
               chi97_lam=lowest_miscal(gchi, MU.FLOOR), chi98_lam=lowest_miscal(gchi, MU.FLOOR_STRICT),
               b1_ndcg=float(b1.ndcg))
    assert sel["cp98_lam"] == sel0["cp_cons_lam"] and sel["cont97_eta"] == sel0["cont_eta"], \
        "CP98 and CONT97 must be the committed B3 and B4"
    (OUT_V / "selected.json").write_text(json.dumps(sel, indent=2))
    log(f"addendum selected: {sel}")
    return sel


# ---------------------------------------------------------------- test: all methods, saved lists, checks

def method_specs(sel0: dict, sel: dict) -> dict:
    """method -> (kind, candidates, lambda, eta, alpha); the ten committed methods first."""
    specs = {m: ("std",) + s for m, s in MU.method_settings(sel0).items()}
    specs.update(CP97=("std", "cons", sel["cp97_lam"], 0.0, 0.0),
                 CONT98=("std", "cons", 0.0, sel["cont98_eta"], 0.0),
                 CHI97=("chi", "cons", sel["chi97_lam"], 0.0, 0.0),
                 CHI98=("chi", "cons", sel["chi98_lam"], 0.0, 0.0),
                 SAPR0=("std", "cons", sel0["sapr_lam"], 0.0, 0.0))
    return specs


def list_path(repeat: int, method: str):
    return LISTS / f"test_r{repeat}_{method}.npz"


def run_test(repeat: int, log=print) -> None:
    sel0 = json.loads((MU.OUT / "val" / "selected.json").read_text())
    sel_path = OUT_V / "selected.json"
    if not sel_path.exists():
        raise FileNotFoundError(f"{sel_path} missing: run and commit the addendum validation first")
    sel = json.loads(sel_path.read_text())
    era = MU.build_era("test", log=log)
    newrel = new_releases(era, release_years())
    specs = method_specs(sel0, sel)
    committed = pd.read_parquet(MU.OUT / "test" / f"repeat{repeat}" / "per_user.parquet")
    out = OUT_T / f"repeat{repeat}"
    out.mkdir(parents=True, exist_ok=True)
    LISTS.mkdir(parents=True, exist_ok=True)
    frames, cache = [], {}
    for method, spec in specs.items():
        t0 = time.perf_counter()
        lists = {run: chain(era, repeat, run, spec, cache) for run in MU.RUNS}
        np.savez_compressed(list_path(repeat, method),
                            **{f"{run}_{j}": lists[run][j].astype(np.int32) for run in MU.RUNS for j in era.models})
        pu = metrics(era, lists, newrel).assign(method=method, repeat=repeat)
        if method in MU.METHODS:  # reproduction check against the committed results
            ref = committed[committed.method == method].reset_index(drop=True)
            cols = [c for c in ref.columns if c not in ("method", "repeat", "run", "userId")]
            mine = pu[ref.columns].reset_index(drop=True)
            assert (mine.userId.to_numpy() == ref.userId.to_numpy()).all(), method
            pd.testing.assert_frame_equal(mine[cols], ref[cols], check_exact=True, check_dtype=False)
        frames.append(pu)
        s = MU.summarise(pu)
        s2 = pu.groupby("update")[["miscal_chi", "new_share"]].mean().mean()
        log(f"addendum r{repeat} {method}: ndcg={s['ndcg']:.4f} miscal={s['miscal']:.4f} "
            f"chi={s2.miscal_chi:.4f} upd={s['upd_jaccard']:.4f} new={s2.new_share:.4f} "
            f"({time.perf_counter() - t0:.0f} s){' [matches committed]' if method in MU.METHODS else ''}")
    pd.concat(frames, ignore_index=True).to_parquet(out / "per_user.parquet", index=False)


def run_test_duor(repeat: int, log=print) -> None:
    """DUoR on the test era (parameter-free, so no validation pick); written next to the other addendum results."""
    era = MU.build_era("test", log=log)
    newrel, pop = new_releases(era, release_years()), duor_inclination(era, log)
    out = OUT_T / f"repeat{repeat}"
    out.mkdir(parents=True, exist_ok=True)
    LISTS.mkdir(parents=True, exist_ok=True)
    t0, cache = time.perf_counter(), {}
    lists = {run: chain(era, repeat, run, ("duor", "cons", 0.0, 0.0, 0.0), cache, pop) for run in MU.RUNS}
    np.savez_compressed(list_path(repeat, "DUOR"),
                        **{f"{run}_{j}": lists[run][j].astype(np.int32) for run in MU.RUNS for j in era.models})
    pu = metrics(era, lists, newrel).assign(method="DUOR", repeat=repeat)
    pu.to_parquet(out / "per_user_duor.parquet", index=False)
    s = MU.summarise(pu)
    log(f"addendum r{repeat} DUOR: ndcg={s['ndcg']:.4f} miscal={s['miscal']:.4f} upd={s['upd_jaccard']:.4f} "
        f"({time.perf_counter() - t0:.0f} s)")


# ---------------------------------------------------------------- combine: CIs and list-level descriptives

METRICS_X = MU.METRICS + ("miscal_chi", "new_share")
CI_METRICS = ("ndcg", "miscal", "miscal_chi", "upd_jaccard", "retrain_jaccard", "new_share")
COMPARISONS = MU.COMPARISONS + (("SAPR-CP97", "SAPR", "CP97"), ("SAPR-CHI97", "SAPR", "CHI97"),
                                ("SAPR98-B3", "SAPR98", "B3"), ("SAPR98-CHI98", "SAPR98", "CHI98"),
                                ("SAPR98-CONT98", "SAPR98", "CONT98"), ("SAPR-SAPR0", "SAPR", "SAPR0"),
                                ("SAPR-DUOR", "SAPR", "DUOR"), ("SAPR98-DUOR", "SAPR98", "DUOR"))
TWINS = {"SAPR": "SAPR0", "B4": "B1", "B5": "SAPR0"}  # B5's lambda equals SAPR's (asserted in combine)


def ci_table(pu: pd.DataFrame) -> pd.DataFrame:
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
                             significant=bool(sig),
                             updates_same_sign=int(sum(np.sign(m) == np.sign(mean) for m in upd)),
                             **{f"r{r}": m for r, m in zip(repeats, rep)}, **{f"u{u}": m for u, m in zip(updates, upd)}))
    return pd.DataFrame(rows)


def load_lists(repeat: int, method: str, era: MU.Era) -> dict:
    z = np.load(list_path(repeat, method))
    return {run: {j: z[f"{run}_{j}"] for j in era.models} for run in MU.RUNS}


def entry_delay(era: MU.Era, L: dict, T: dict, newrel: dict) -> dict:
    """Pairs (user, new release) that the twin shows at j and the method did not show at j - 1: counts of the
    first update at which the method shows it (0, 1, 2+ updates later) or never."""
    ups = era.updates
    counts = dict(same=0, one=0, later=0, never=0)
    for i, j in enumerate(ups):
        lj, lp, tj = L[j], L[j - 1], T[j]
        rows = np.flatnonzero((lj >= 0).any(1) & (lp >= 0).any(1))
        for u in rows:
            cand = np.setdiff1d(tj[u][np.isin(tj[u], newrel[j])], lp[u])
            for m in cand:
                d = next((k for k, jj in enumerate(ups[i:]) if m in L[jj][u]), None)
                counts["never" if d is None else ("same" if d == 0 else "one" if d == 1 else "later")] += 1
    return counts


def kept_added(era: MU.Era, L: dict) -> dict:
    """Hit rates of items kept from the previous list and of newly added items, returning evaluated users."""
    k_hit = k_n = a_hit = a_n = 0
    for j in era.updates:
        st = era.steps[j]
        for u in np.flatnonzero(st.elig & era.steps[j - 1].known):
            cur, prev = L[j][u][L[j][u] >= 0], L[j - 1][u][L[j - 1][u] >= 0]
            if not len(prev):
                continue
            rel = st.rel[int(era.users[u])]
            kept = np.isin(cur, prev)
            hit = np.isin(cur, rel)
            k_hit, k_n = k_hit + int(hit[kept].sum()), k_n + int(kept.sum())
            a_hit, a_n = a_hit + int(hit[~kept].sum()), a_n + int((~kept).sum())
    return dict(kept_items=k_n, kept_hit=k_hit / max(k_n, 1), added_items=a_n, added_hit=a_hit / max(a_n, 1))


def combine(log=print) -> None:
    sel0 = json.loads((MU.OUT / "val" / "selected.json").read_text())
    assert sel0["b5_lam"] == sel0["sapr_lam"], "B5's no-blend twin is SAPR0 only when the lambdas match"
    reps = sorted(int(p.name[6:]) for p in OUT_T.glob("repeat*"))
    files = [OUT_T / f"repeat{r}" / f for r in reps for f in ("per_user.parquet", "per_user_duor.parquet")]
    assert all(f.exists() for f in files), "run add-test and add-duor for every repeat first"
    pu = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    methods = list(dict.fromkeys(pu.method))
    pd.DataFrame([dict(method=m, **{k: float(pu[pu.method == m].groupby("update")[k].mean().mean())
                                    for k in METRICS_X}) for m in methods]).to_csv(OUT_T / "summary_all.csv",
                                                                                   index=False)
    pu.groupby(["method", "update"])[list(METRICS_X)].mean().reset_index().to_csv(OUT_T / "per_update.csv",
                                                                                    index=False)
    ci = ci_table(pu)
    ci.to_csv(OUT_T / "ci.csv", index=False)
    era = MU.build_era("test", log=log)
    newrel = new_releases(era, release_years())
    desc = []
    for r in reps:
        lists = {m: load_lists(r, m, era) for m in set(TWINS) | set(TWINS.values()) | {"B3", "CHI97", "DUOR"}}
        for run in MU.RUNS:
            for m in lists:
                for j in era.updates:
                    e = era.steps[j].elig
                    shown = lists[m][run][j][e]
                    desc.append(dict(repeat=r, run=run, method=m, update=j, kind="distinct_new",
                                     value=len(np.unique(shown[np.isin(shown, newrel[j])]))))
                d = kept_added(era, lists[m][run])
                desc += [dict(repeat=r, run=run, method=m, update=-99, kind=k, value=v) for k, v in d.items()]
            for m, twin in TWINS.items():
                d = entry_delay(era, lists[m][run], lists[twin][run], newrel)
                desc += [dict(repeat=r, run=run, method=m, update=-99, kind=f"delay_{k}", value=v)
                         for k, v in d.items()]
    pd.DataFrame(desc).to_csv(OUT_T / "descriptives.csv", index=False)
    for x in ci.itertuples():
        log(f"{x.comparison} {x.metric}: {x.mean:+.4f} [{x.lo:+.4f}, {x.hi:+.4f}] sig={x.significant} "
            f"updates={x.updates_same_sign}/{len(era.updates)}")
