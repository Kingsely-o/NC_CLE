"""Current SI model-order figure from the frozen sweep and sensitivity table."""
from pathlib import Path
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
STATE = Path(os.environ.get("CLE_STATE", Path(
    os.environ.get("SINGAPORE_DATA_ROOT", ROOT / "singapore/data")) / "state"))
ROB = ROOT / "singapore/reference/model_order"
OUT = Path(os.environ.get("CLE_FIGURES", ROOT / "singapore/output/figures"))
TEXT_W_IN = 162 / 25.4
ARI_FLOOR = 0.75
ORDER = ["linear_corridor", "radial", "mixed_chaotic", "organic", "grid_like"]
NAME = dict(zip(ORDER, ["Corridor", "Radial", "Mixed", "Organic", "Gridiron"]))
COL = dict(zip(ORDER, ["#d1495b", "#e07a5f", "#8d99ae", "#3d5a80", "#2a9d8f"]))

def fig_model_order() -> None:
    ks = pd.read_csv(STATE / "k_selection.csv")
    sens = pd.read_csv(ROB / "k_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W_IN, TEXT_W_IN * 0.42),
                             dpi=600)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.16,
                        wspace=0.28)

    ax = axes[0]
    ax.plot(ks["K"], ks["bootstrap_ari"], "o-", color="#3d5a80", lw=1.1,
            ms=3, label="split-half stability (ARI)")
    ax.fill_between(ks["K"], ks["ari_min"], ks["bootstrap_ari"],
                    color="#3d5a80", alpha=0.15,
                    label="worst of three splits")
    ax.axhline(ARI_FLOOR, ls="--", lw=0.9, color="#d1495b")
    ax.text(ks["K"].max(), ARI_FLOOR + 0.015, "pre-specified floor 0.75",
            ha="right", fontsize=5.8, color="#d1495b")
    best = ks.loc[ks["bootstrap_ari"].idxmax()]
    ax.scatter([best["K"]], [best["bootstrap_ari"]], s=52, facecolor="none",
               edgecolor="#d1495b", lw=1.0, zorder=5)
    ax.annotate(f"fallback selects K = {int(best['K'])} "
                f"({best['bootstrap_ari']:.2f})",
                (best["K"], best["bootstrap_ari"] - 0.015),
                xytext=(best["K"], 0.30), textcoords="data",
                ha="center", fontsize=5.8, color="#d1495b",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#d1495b",
                                shrinkA=2, shrinkB=3))
    k5 = ks.loc[ks["K"] == 5].iloc[0]
    ax.scatter([5], [k5["bootstrap_ari"]], s=60, facecolor="none",
               edgecolor="#2a9d8f", lw=1.1, zorder=6)
    ax.annotate(f"K = 5 adopted ({k5['bootstrap_ari']:.2f})",
                (5, k5["bootstrap_ari"] + 0.015),
                xytext=(5, 0.90), textcoords="data",
                ha="center", fontsize=5.8,
                fontweight="bold", color="#2a9d8f",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#2a9d8f",
                                shrinkA=2, shrinkB=3))
    ax.set_xlabel("number of congested states $K$", fontsize=7)
    ax.set_ylabel("split-half stability (adjusted Rand index)", fontsize=7)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(ks["K"])
    ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    ax.set_title("a", loc="left", fontsize=9, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    for c in ORDER:
        ax.plot(sens["K"], sens[c], "o-", ms=2.8, lw=1.0, color=COL[c],
                label=NAME[c])
    ax.set_xlabel("number of congested states $K$", fontsize=7,
                  labelpad=15)
    ax.set_ylabel("distinct morphologies per event", fontsize=7)
    ax.set_xticks(sens["K"])
    ax.tick_params(labelsize=6.5)
    ax.set_ylim(0.9, 4.0)
    ax.legend(fontsize=6, frameon=False, ncol=2, loc="lower right",
              columnspacing=1.0, handletextpad=0.4,
              borderaxespad=0.6)
    ax.set_title("b", loc="left", fontsize=9, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    for _, r in sens.iterrows():
        ax.text(r["K"], -0.145, f"{r['p_linear_lt_grid']:.1e}",
                transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=5.2, color="#555555", clip_on=False)
    ax.text(sens["K"].min() - 0.45, -0.145, "p",
            transform=ax.get_xaxis_transform(), ha="right", va="top",
            fontsize=5.2, color="#555555", clip_on=False)
    ax.set_xlim(2.45, 8.45)
    # The 72-day corpus absorbed the contrast at K = 4 (corridor and
    # branched forms merged) and this panel carried a shaded band saying so.
    # On 103 days the contrast is significant at every K in the sweep
    # (K = 4: p = 2.0e-22), so the band and its annotation are gone.

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"figS3_model_order.{ext}", bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)
    print("written figS3_model_order")

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_model_order()
