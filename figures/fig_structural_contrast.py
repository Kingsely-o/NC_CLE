"""Fig 4: the structural contrast and its size
defence in one exhibit, owned by the Results headline subsection.

a  Distinct morphologies visited per event by class (95% CI): how many
   forms an event passes through.
b  Dominance, the share of an event's active frames whose largest congested
   component holds at least 80% of the congested length (95% CI): whether
   congestion travels as one body or several. The measure carries no
   occupancy floor, so unlike a thresholded archetype indicator it
   cannot inherit the extent of the substrate window.
c  Dominance against peak congested extent for corridor and gridded
   networks in pre-fixed logarithmic bins, repertoire in the inset: the
   continuous size profile behind the quartile tests.
d  Size-adjusted class contrasts against corridor networks (dominance,
   percentage points, SEs clustered on 2 km cells), so the size defence
   sits beside the contrast it defends.

Class colours match the other class-coloured figures. Panels are built
from the state layer; the coefficients in the forest panel are read from
<CLE_OUT>/dynamics/dynamics_contrasts.json, the values quoted in Results.
"""
from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica",
                                          "DejaVu Sans"]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cle import paths

STATE = paths.STATE_DIR
OUT = paths.FIG_DIR
ORDER = ["linear_corridor", "radial", "mixed_chaotic", "organic",
         "grid_like"]
NAME = {"linear_corridor": "Corridor", "radial": "Radial",
        "mixed_chaotic": "Mixed", "organic": "Organic",
        "grid_like": "Gridiron"}
COL = {"linear_corridor": "#e07b39", "radial": "#3b6bb5",
       "mixed_chaotic": "#7b5cb8", "organic": "#2a8a8c",
       "grid_like": "#3d8b4f"}
MIN_N = 20
TEXT_W_IN = 162 / 25.4    # render at the printed width
# Panel c bins peak congested extent continuously rather than by quartile.
# The edges are fixed in advance and are not data-driven.
SIZE_BINS = [0.0, 0.5, 0.8, 1.2, 1.6, 2.2, 3.0, 4.5, np.inf]
MIN_BIN_N = 8
SIZE_TRACE: dict[str, tuple[list[float], list[float]]] = {}
# Forest panel: the size-adjusted dominance contrasts, corridor reference.
FOREST_ORDER = ["radial", "mixed", "gridded", "organic"]
FOREST_NAME = {"radial": "Radial", "mixed": "Mixed",
               "gridded": "Gridiron", "organic": "Organic"}
FOREST_COL = {"radial": COL["radial"], "mixed": COL["mixed_chaotic"],
              "gridded": COL["grid_like"], "organic": COL["organic"]}


def main() -> None:
    paths.ensure(OUT)
    fr = pd.read_csv(STATE / "frame_state_table.csv.gz",
                     usecols=["event_id", "state", "A", "Rmax",
                              "n_active_links", "dominant_substrate_type"])
    sig = pd.read_csv(STATE / "event_substrate_signatures.csv",
                      usecols=["event_id", "alpha", "alpha_raw",
                               "peak_cov_km"]).set_index("event_id")
    contrasts = json.loads(
        (paths.DYNAMICS_DIR / "dynamics_contrasts.json").read_text()
    )["class_models"]["dominance_share"]["contrasts"]
    act = fr[fr["A"] > 0]

    ev = pd.DataFrame({
        "rep": act.groupby("event_id")["state"].nunique(),
        "cls": act.groupby("event_id")["dominant_substrate_type"].first(),
    })
    # Dominance without an occupancy floor: the share of active frames in
    # which one component holds most of the congested length.
    ev["dom"] = (act["Rmax"] >= 0.8).groupby(act["event_id"]).mean() \
        .reindex(ev.index)
    ev["peak"] = sig["peak_cov_km"].reindex(ev.index)
    keep = [c for c in ORDER if (ev["cls"] == c).sum() >= MIN_N]

    fig, axes2 = plt.subplots(2, 2, figsize=(TEXT_W_IN, TEXT_W_IN * 0.80),
                              dpi=600)
    fig.subplots_adjust(left=0.085, right=0.975, top=0.94, bottom=0.085,
                        wspace=0.32, hspace=0.42)
    axes = [axes2[0, 0], axes2[0, 1], axes2[1, 0], axes2[1, 1]]

    # (a) repertoire
    ax = axes[0]
    means, errs = [], []
    for c in keep:
        v = ev.loc[ev["cls"] == c, "rep"].to_numpy(float)
        means.append(v.mean())
        errs.append(1.96 * v.std(ddof=1) / np.sqrt(len(v)))
    xs = np.arange(len(keep))
    ax.bar(xs, means, yerr=errs, capsize=2.2,
           color=[COL[c] for c in keep], edgecolor="white", linewidth=0.6,
           error_kw={"lw": 0.8})
    for x, m, e, c in zip(xs, means, errs, keep):
        ax.text(x, m + e + 0.06, f"{m:.2f}", ha="center", fontsize=6,
                fontweight="bold")
        ax.text(x, 0.08, f"n={int((ev['cls'] == c).sum()):,}", ha="center",
                fontsize=5.4, color="white")
    ax.set_xticks(xs, [NAME[c] for c in keep], fontsize=6.5)
    ax.set_ylabel("distinct morphologies per event", fontsize=7)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_ylim(0, max(means) + 0.6)
    ax.set_title("a", loc="left", fontsize=9, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    # (b) dominance by class, the companion contrast to panel a
    ax = axes[1]
    dmeans, derrs = [], []
    for c in keep:
        v = ev.loc[ev["cls"] == c, "dom"].to_numpy(float)
        dmeans.append(100 * v.mean())
        derrs.append(100 * 1.96 * v.std(ddof=1) / np.sqrt(len(v)))
    ax.bar(xs, dmeans, yerr=derrs, capsize=2.2,
           color=[COL[c] for c in keep], edgecolor="white", linewidth=0.6,
           error_kw={"lw": 0.8})
    for x, m, e in zip(xs, dmeans, derrs):
        ax.text(x, m + e + 1.6, f"{m:.0f}%", ha="center", fontsize=6,
                fontweight="bold")
    ax.set_xticks(xs, [NAME[c] for c in keep], fontsize=6.5)
    ax.set_ylabel("active frames with one dominant\ncluster (%)",
                  fontsize=7)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_ylim(0, 100)
    ax.set_title("b", loc="left", fontsize=9, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    # (c) both contrasts against event size, on a continuous axis.
    # A quartile axis hides the shape of the size dependence: the fourth
    # quartile alone spans two orders of magnitude, and on it the two classes
    # look like two lines drifting apart. Binned continuously they do
    # something more specific. Corridor events hold one dominant cluster at
    # about the same rate whatever their size, gridded events start at the
    # same rate and lose it as they grow, and the two agree at the smallest
    # sizes. Dominance is the primary outcome, so it takes the main axis and
    # the confidence ribbons; the repertoire keeps an inset.
    ax = axes[2]
    for c, mk in (("linear_corridor", "o"), ("grid_like", "s")):
        block = ev[ev["cls"] == c]
        bx, mid, lo_b, hi_b, reps = [], [], [], [], []
        for lo, hi in zip(SIZE_BINS[:-1], SIZE_BINS[1:]):
            b = block[(block["peak"] >= lo) & (block["peak"] < hi)]
            if len(b) < MIN_BIN_N:
                continue
            v = b["dom"].to_numpy(float)
            half = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
            bx.append(float(b["peak"].median()))
            mid.append(100 * v.mean())
            lo_b.append(max(0.0, 100 * (v.mean() - half)))
            hi_b.append(min(100.0, 100 * (v.mean() + half)))
            reps.append(float(b["rep"].mean()))
        ax.fill_between(bx, lo_b, hi_b, color=COL[c], alpha=0.16,
                        linewidth=0)
        ax.plot(bx, mid, marker=mk, ms=3.4, lw=1.5, color=COL[c],
                label=NAME[c])
        SIZE_TRACE[c] = (bx, reps)

    ax.set_xscale("log")
    ax.set_xticks([0.3, 0.5, 1, 2, 4, 8])
    ax.get_xaxis().set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_xlim(0.25, 9.0)
    ax.set_xlabel("peak congested extent (km)", fontsize=7)
    ax.set_ylabel("active frames with one dominant\ncluster (%)", fontsize=7)
    ax.tick_params(labelsize=6.5)
    # The corridor trace runs along the top of the panel, so the inset takes
    # the empty lower-left corner and the legend the space above the traces.
    ax.legend(fontsize=6.5, frameon=False, loc="upper left",
              bbox_to_anchor=(0.0, 1.03), handlelength=1.4)
    ax.set_title("c", loc="left", fontsize=9, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    axi = ax.inset_axes([0.06, 0.06, 0.40, 0.28])
    for c, mk in (("linear_corridor", "o"), ("grid_like", "s")):
        bx, reps = SIZE_TRACE[c]
        axi.plot(bx, reps, marker=mk, ms=2.2, lw=1.0, color=COL[c])
    axi.set_xscale("log")
    axi.set_xticks([0.5, 2, 8])
    axi.get_xaxis().set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axi.minorticks_off()
    axi.tick_params(labelsize=4.8, length=1.8, pad=1.0)
    axi.set_title("distinct morphologies", fontsize=5.2, pad=2.0)
    axi.spines[["top", "right"]].set_visible(False)

    # (d) size-adjusted class contrasts, corridor as reference; the numbers
    # are the coefficient set quoted in Results (dynamics_contrasts.json).
    ax = axes[3]
    yy = np.arange(len(FOREST_ORDER))[::-1]
    for y, name in zip(yy, FOREST_ORDER):
        term = contrasts[name]
        lo, hi = term["ci"]
        colour = FOREST_COL[name]
        ax.plot([100 * lo, 100 * hi], [y, y], color=colour, lw=1.8,
                solid_capstyle="round")
        ax.scatter(100 * term["coef"], y, s=24, color=colour,
                   edgecolor="white", zorder=3)
        # exact p instead of "n.s." for the non-significant contrast
        # (journal statistics policy)
        mark = f"p = {term['p']:.2f}" if term["p"] > 0.05 else ""
        ax.text(100 * term["coef"], y + 0.26,
                f"{100 * term['coef']:+.0f} {mark}".strip(),
                ha="center", fontsize=6, color=colour)
    ax.axvline(0, color="#9ca3af", lw=0.9)
    ax.set_yticks(yy, [FOREST_NAME[n] for n in FOREST_ORDER], fontsize=6.5)
    ax.set_xlabel("difference from corridor networks in frames with\n"
                  "one dominant cluster (percentage points, 95% CI)",
                  fontsize=6.5)
    ax.set_xlim(-38, 10)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("d", loc="left", fontsize=9, fontweight="bold")

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig4_structural_contrast.{ext}",
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("written fig4_structural_contrast", flush=True)


if __name__ == "__main__":
    main()
