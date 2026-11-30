"""Figure for the chained six-monthly updates (results/multi) -> results/figures/multi/fig_multi.png.

Left: validation trade-off between accuracy and update stability for every grid point that passes the
miscalibration cut (<= 60% of the consensus), SAPR's (lambda, eta) family next to the score-blending family
(lambda, alpha), as fixed in results/multi/protocol.md. Right: test update stability at each of the five updates.
Same palette as scripts/make_figures_v3.py, plus one hue for the blending baseline. Run with PYTHONPATH=.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sapr import config as C
from sapr import multi as MU

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
COL = {"als": "#52514e", "cp": "#eb6834", "cont": "#eda100", "sapr": "#2a78d6", "blend": "#7b4fc9"}
V, T = C.RESULTS / "multi" / "val", C.RESULTS / "multi" / "test"
OUT = C.RESULTS / "figures" / "multi"

plt.rcParams.update({
    "font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight",
    "legend.frameon": False, "axes.axisbelow": True, "axes.formatter.useoffset": False})


def frontier(d):
    """Upper envelope: the highest update stability reachable at or above each accuracy level."""
    d = d.sort_values("x", ascending=False)
    return d.x.to_numpy(), np.maximum.accumulate(d.upd_jaccard.to_numpy())


def panel_val(ax, g, sel):
    b1 = g[(g.cand == "cons") & (g.lam == 0) & (g.eta == 0)].iloc[0]
    g = g.assign(x=100 * g.ndcg / b1.ndcg)
    ok = g.miscal <= MU.CAL_CUT * b1.miscal
    fams = (("sapr", g[(g.cand == "cons") & ok], "SAPR family (λ, η)"),
            ("blend", g[(g.cand == "blend") & ok], "Blending + CP (λ, α)"))
    for key, d, lab in fams:
        ax.scatter(d.x, d.upd_jaccard, s=12, color=COL[key], alpha=0.35, lw=0, zorder=2)
        x, y = frontier(d)
        ax.step(x, y, where="post", color=COL[key], lw=1.8, zorder=3)
        ax.annotate(lab, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7.5,
                    color=COL[key], fontweight="bold", va="center")
    for f in (MU.FLOOR, MU.FLOOR_STRICT):
        ax.axvline(100 * f, color=MUTED, lw=0.8, ls="--", zorder=1)
        ax.text(100 * f, 0.905, f"{100 * f:.0f}%", fontsize=7, color=MUTED, ha="center", va="bottom")
    pick = {"SAPR": ("cons", sel["sapr_lam"], sel["sapr_eta"], 0.0, "sapr"),
            "B5": ("blend", sel["b5_lam"], 0.0, sel["b5_alpha"], "blend"),
            "SAPR98": ("cons", sel["sapr98_lam"], sel["sapr98_eta"], 0.0, "sapr"),
            "B5_98": ("blend", sel["b5_98_lam"], 0.0, sel["b5_98_alpha"], "blend")}
    for name, (cand, lam, eta, a, key) in pick.items():
        r = g[(g.cand == cand) & (g.lam == lam) & (g.eta == eta) & (g.alpha == a)].iloc[0]
        ax.scatter([r.x], [r.upd_jaccard], s=70, facecolor=COL[key], edgecolor=INK, lw=0.9, zorder=4)
    b3 = g[(g.cand == "cons") & (g.lam == sel["cp_cons_lam"]) & (g.eta == 0)].iloc[0]
    for r, lab, key, m, off in ((b1, "Consensus,\nno re-ranking", "als", "s", (7, 0)), (b3, "CP", "cp", "D", (-7, 0))):
        ax.plot([100 * r.ndcg / b1.ndcg], [r.upd_jaccard], marker=m, ms=6, color=COL[key], ls="none", zorder=4)
        ax.annotate(lab, (100 * r.ndcg / b1.ndcg, r.upd_jaccard), xytext=off, textcoords="offset points",
                    fontsize=7, color=INK, ha="left" if off[0] > 0 else "right", va="center")
    ax.set_xlim(100.4, 93.6)  # accuracy falls to the right
    ax.set_ylim(0.6, 0.92)
    ax.set(xlabel="NDCG@10, % of the consensus (falls to the right)", ylabel="Update stability (Jaccard@10) ↑")
    ax.set_title("(a) Validation: points with ≥ 40% less miscalibration", loc="left", fontsize=9)


def panel_test(ax, pu_upd, sel):
    lab = {"B1": ("Consensus", "als"), "B3": ("CP", "cp"), "B4": ("Continuity only", "cont"),
           "B5": ("Blending + CP", "blend"), "SAPR": ("SAPR", "sapr")}
    ups = sorted(pu_upd["update"].unique())
    dates = [pd.Timestamp(MU.utc(MU.T(j))).strftime("%b\n%Y") for j in ups]
    for m, (name, key) in lab.items():
        d = pu_upd[pu_upd.method == m].set_index("update").upd_jaccard.reindex(ups)
        ax.plot(range(len(ups)), d.to_numpy(), marker="o", ms=4, color=COL[key], lw=1.6)
        ax.annotate(name, (len(ups) - 1, d.iloc[-1]), xytext=(6, 0), textcoords="offset points", fontsize=7.5,
                    color=COL[key], fontweight="bold" if m == "SAPR" else "normal", va="center")
    ax.set_xticks(range(len(ups)), dates)
    ax.set_xlim(-0.3, len(ups) + 0.9)
    ax.set_ylim(0.6, 0.92)
    ax.set(xlabel="Model update (date of the updated model)", ylabel="Update stability (Jaccard@10) ↑")
    ax.set_title("(b) Test: each of the five updates", loc="left", fontsize=9)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sel = json.loads((V / "selected.json").read_text())
    g = pd.read_csv(V / "grid.csv")
    pu_upd = pd.read_csv(T / "per_update.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})
    panel_val(axes[0], g, sel)
    panel_test(axes[1], pu_upd, sel)
    fig.tight_layout()
    fig.savefig(OUT / "fig_multi.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
