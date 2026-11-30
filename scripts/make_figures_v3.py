"""SAPR (v3) figures. One hue per method family (validated palette), filled = consensus, hollow = single model.
Every series is directly labelled (the aqua/yellow hues are below 3:1 contrast on white)."""
import json
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from sapr import config as C

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
FAM = {"als": "#52514e", "cp": "#eb6834", "cont": "#eda100", "sapr": "#2a78d6"}
M = {  # method -> (label, family, filled)
    "B0": ("ALS", "als", False), "B1": ("ALS consensus", "als", True),
    "B2": ("Calibrated popularity (CP)", "cp", False), "B3": ("CP on consensus", "cp", True),
    "B4": ("Continuity only", "cont", True), "SAPR": ("SAPR (proposed)", "sapr", True),
    "A1": ("SAPR without consensus", "sapr", False)}
ORDER = list(M)
V, T = C.RESULTS / "v3" / "val", C.RESULTS / "v3" / "test"
OUT = C.RESULTS / "figures" / "v3"

plt.rcParams.update({
    "font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight",
    "legend.frameon": False, "axes.axisbelow": True, "axes.formatter.useoffset": False})


def kw(m, ms=8):
    _, fam, filled = M[m]
    return dict(marker="o" if fam == "sapr" else {"als": "s", "cp": "D", "cont": "^"}[fam], ms=ms, color=FAM[fam],
                mec=FAM[fam], mfc=FAM[fam] if filled else SURFACE, mew=1.6, ls="none")


def fig1_tradeoff():
    g = pd.read_csv(V / "grid_cons.csv")
    sel = json.loads((V / "selected.json").read_text())
    floor = 0.97 * sel["b1_ndcg"]
    etas = sorted(g.eta.unique())
    ramp = ["#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]  # one-hue ordinal ramp
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for e, col in zip(etas, ramp):
        d = g[g.eta == e].sort_values("lam")
        ax.plot(d.miscal, d.upd_jaccard, color=col, lw=1.6, zorder=2)
        ok = d.ndcg >= floor - 1e-12
        ax.scatter(d.miscal[ok], d.upd_jaccard[ok], color=col, s=22, zorder=3)
        ax.scatter(d.miscal[~ok], d.upd_jaccard[~ok], facecolor=SURFACE, edgecolor=col, s=22, lw=1.2, zorder=3)
        last = d.iloc[0]
        ax.annotate(f"η = {e:g}", (last.miscal, last.upd_jaccard), xytext=(6, 0), textcoords="offset points",
                    fontsize=7.5, color=INK, va="center")
    s = g[(g.lam == sel["sapr_lam"]) & (g.eta == sel["sapr_eta"])].iloc[0]
    ax.scatter([s.miscal], [s.upd_jaccard], s=180, facecolor="none", edgecolor=INK, lw=1.2, zorder=4)
    ax.annotate(f"SAPR selected (λ = {sel['sapr_lam']:g}, η = {sel['sapr_eta']:g})", (s.miscal, s.upd_jaccard),
                xytext=(14, -18), textcoords="offset points", fontsize=8, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    ax.set_xlabel("Popularity miscalibration (JS) — lower is better; λ grows to the left along each line")
    ax.set_ylabel("Stability after a model update (Jaccard@10) ↑")
    ax.set_title("Validation trade-off of the SAPR re-ranker (hollow points fall below the NDCG floor)",
                 loc="left", fontsize=9.5)
    fig.savefig(OUT / "fig1_tradeoff_validation.png")
    plt.close(fig)


def fig2_methods(s):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    place = {"B0": (8, -10), "B1": (8, 4), "B2": (8, -10), "B3": (8, 4), "B4": (-8, -12), "SAPR": (8, 6),
             "A1": (8, -12)}
    for m in ORDER:
        r = s.loc[m]
        for ax, (x, y) in zip(axes, (("miscal", "upd_jaccard"), ("ndcg", "upd_jaccard"))):
            ax.errorbar(r[f"{x}_mean"], r[f"{y}_mean"],
                        xerr=[[r[f"{x}_mean"] - r[f"{x}_min"]], [r[f"{x}_max"] - r[f"{x}_mean"]]],
                        yerr=[[r[f"{y}_mean"] - r[f"{y}_min"]], [r[f"{y}_max"] - r[f"{y}_mean"]]],
                        elinewidth=1, ecolor=FAM[M[m][1]], **kw(m, 9 if m == "SAPR" else 7))
            dx, dy = place[m]
            ax.annotate(M[m][0], (r[f"{x}_mean"], r[f"{y}_mean"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.5, color=INK, ha="right" if dx < 0 else "left",
                        fontweight="bold" if m == "SAPR" else "normal")
    axes[0].set(xlabel="Popularity miscalibration (JS) ↓", ylabel="Stability after a model update (Jaccard@10) ↑")
    axes[0].set_title("Calibration vs update stability", loc="left", fontsize=9)
    axes[1].set(xlabel="NDCG@10 ↑ (zoomed axis)")
    axes[1].set_title("Accuracy vs update stability", loc="left", fontsize=9)
    axes[1].set_xlim(s.ndcg_min.min() - 0.0015, s.ndcg_max.max() + 0.003)
    fig.suptitle("Test results (2017–2019), mean of 3 repeats; whiskers = repeat range; filled = consensus of "
                 "3 models, hollow = single model", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_methods_test.png")
    plt.close(fig)


def fig3_churn(s):
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    y = np.arange(len(ORDER))[::-1]
    for yi, m in zip(y, ORDER):
        r = s.loc[m]
        u, n = r.churn_useful_mean * 10, r.churn_unnec_mean * 10
        ax.barh(yi, u, color=FAM[M[m][1]], height=0.62, edgecolor=SURFACE, linewidth=2)
        ax.barh(yi, n, left=u, color=FAM[M[m][1]], alpha=0.35, height=0.62, edgecolor=SURFACE, linewidth=2)
        ax.text(u + n + 0.06, yi, f"{u + n:.2f} changed ({n:.2f} not relevant)", va="center", fontsize=7.5,
                color=INK)
    ax.set_yticks(y, [M[m][0] for m in ORDER], fontsize=8)
    ax.set_xlabel("Movies (of 10) that change after the model update, per returning user")
    ax.set_xlim(0, 5.6)
    ax.grid(axis="y", visible=False)
    ax.set_title("Useful churn (solid: new movie is relevant) vs unnecessary churn (light) — test", loc="left",
                 fontsize=9.5)
    fig.savefig(OUT / "fig3_churn_test.png")
    plt.close(fig)


def fig4_stability(s):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    y = np.arange(len(ORDER))[::-1]
    for ax, col, title in ((axes[0], "retrain_jaccard", "Retrain stability (Jaccard@10 between independent "
                                                         "runs) ↑"),
                           (axes[1], "cal_stab", "Calibration stability: change of popularity mix after update "
                                                 "(JS) ↓")):
        for yi, m in zip(y, ORDER):
            r = s.loc[m]
            ax.plot([r[f"{col}_min"], r[f"{col}_max"]], [yi, yi], color=FAM[M[m][1]], lw=1)
            ax.plot([r[f"{col}_mean"]], [yi], **kw(m, 8))
            ax.annotate(f"{r[f'{col}_mean']:.3f}", (r[f"{col}_mean"], yi), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=7, color=INK)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.6, len(ORDER) - 0.2)
    axes[0].set_yticks(y, [M[m][0] for m in ORDER], fontsize=8)
    fig.suptitle("Stability beyond list overlap — test, mean of 3 repeats (line = repeat range)", x=0.01, ha="left",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_stability_test.png")
    plt.close(fig)


def fig5_user_groups(pu):
    pdata = pickle.loads((C.DATA_PROC / "v3_phase_test.pkl").read_bytes())
    head = pd.Series(pdata.P2[:, 0], index=pdata.users)
    elig = pd.Series(pdata.n_pos2 >= C.MIN_POS, index=pdata.users)
    h = head[elig]
    terc = pd.qcut(h.rank(method="first"), 3, labels=["Niche", "Balanced", "Mainstream"])
    d = pu[pu.method.isin(["B1", "B3", "SAPR"])].copy()
    d["grp"] = d.userId.map(terc)
    d = d.dropna(subset=["grp"])
    agg = d.groupby(["method", "grp"], observed=True)[["miscal", "upd_jaccard"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2))
    x = np.arange(3)
    for ax, col, title in ((axes[0], "miscal", "Popularity miscalibration (JS) ↓"),
                           (axes[1], "upd_jaccard", "Stability after a model update (Jaccard@10) ↑")):
        for m in ("B1", "B3", "SAPR"):
            vals = [agg.loc[(m, gname), col] for gname in ["Niche", "Balanced", "Mainstream"]]
            ax.plot(x, vals, lw=2, label=M[m][0], **{k: v for k, v in kw(m, 7).items() if k != "ls"})
        ax.set_xticks(x, ["Niche", "Balanced", "Mainstream"])
        ax.set_title(title, loc="left", fontsize=9)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.suptitle("Results by user popularity taste (terciles of the user's popular-movie share) — test",
                 x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.legend(h_, l_, loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(OUT / "fig5_user_groups_test.png")
    plt.close(fig)


def fig6_ci():
    ci = pd.read_csv(T / "ci.csv")
    comps = ["SAPR-B1", "SAPR-B3", "SAPR-B4", "SAPR-A1", "B3-B1"]
    names = {"SAPR-B1": "SAPR − ALS consensus", "SAPR-B3": "SAPR − CP on consensus",
             "SAPR-B4": "SAPR − continuity only", "SAPR-A1": "SAPR − SAPR without consensus",
             "B3-B1": "CP on consensus − ALS consensus"}
    metrics = [("ndcg", "Δ NDCG@10"), ("miscal", "Δ miscalibration (↓ better)"),
               ("upd_jaccard", "Δ update stability"), ("retrain_jaccard", "Δ retrain stability")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.0), sharey=True)
    y = np.arange(len(comps))[::-1]
    for ax, (met, title) in zip(axes, metrics):
        d = ci[ci.metric == met].set_index("comparison").reindex(comps)
        ax.axvline(0, color=MUTED, lw=1)
        for yi, (cname, r) in zip(y, d.iterrows()):
            col = FAM["sapr"] if cname.startswith("SAPR") else FAM["cp"]
            ax.errorbar(r["mean"], yi, xerr=[[r["mean"] - r.lo], [r.hi - r["mean"]]], fmt="o", color=col,
                        mfc=col if r.significant else SURFACE, ms=6, lw=1.6, capsize=3)
            ax.scatter([r.r0, r.r1, r.r2], [yi - 0.25] * 3, s=9, color=col, alpha=0.6, lw=0)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    axes[0].set_yticks(y, [names[c] for c in comps], fontsize=8)
    fig.suptitle("Pre-declared paired comparisons on the test split (95% bootstrap CI; filled = significant; "
                 "dots = per-repeat means)", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_ci_test.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(T / "summary_all.csv").set_index("method")
    reps = sorted(p.name for p in T.glob("repeat*"))
    per_user = pd.concat([pd.read_parquet(T / r / "per_user.parquet") for r in reps], ignore_index=True)
    fig1_tradeoff()
    fig2_methods(summary)
    fig3_churn(summary)
    fig4_stability(summary)
    fig5_user_groups(per_user)
    fig6_ci()
    print(sorted(p.name for p in OUT.iterdir()))
