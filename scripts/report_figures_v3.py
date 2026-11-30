"""Report-only scalability figure (results/figures/v3/).

The architecture and workflow diagrams are draw.io files: see scripts/drawio_figures_v3.py.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures" / "v3"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"


def scalability(path):
    p = pd.read_csv(ROOT / "results" / "scaling" / "prep_raw.csv")
    m = pd.read_csv(ROOT / "results" / "scaling" / "model.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for mode, col, mk, lab in (("cold", BLUE, "o", "CSV re-read (cold)"), ("cached", ORANGE, "s", "input cached")):
        g = p[p["mode"] == mode].groupby("rows")
        med = g.prep_total.median()
        axes[0].plot(med.index / 1e6, med, color=col, marker=mk, lw=2, label=lab)
        axes[0].fill_between(med.index / 1e6, g.prep_total.min(), g.prep_total.max(), color=col, alpha=0.15, lw=0)
        axes[1].plot(med.index / 1e6, g.peak_mb.median() / 1024, color=col, marker=mk, lw=2, label=lab)
    axes[0].set(xlabel="Ratings (millions)", ylabel="Seconds")
    axes[0].set_title("Spark preparation time (median of 3)", loc="left", fontsize=9)
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].set(xlabel="Ratings (millions)", ylabel="GB")
    axes[1].set_ylim(0, None)
    axes[1].set_title("Peak memory during preparation", loc="left", fontsize=9)
    axes[2].plot(m.rows / 1e6, m.als_seconds, color=GREEN, marker="^", lw=2)
    axes[2].set(xlabel="Ratings (millions)", ylabel="Seconds")
    axes[2].set_title("Spark explicit ALS training (rank 40, one run per size)", loc="left", fontsize=9)
    for ax in axes:
        ax.grid(True, color="#e4e3df", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    scalability(FIG / "fig_scalability.png")
    print("ok")
