"""Supplementary Fig. 7: identification and inference checks.

a  The dominance contrast between corridor and gridiron networks under five
   definitions of the substrate window: the published window buffered around
   the full event footprint, and fixed-radius discs anchored at the onset
   centroid, which cannot inherit the event's extent or shape.
b  The repertoire contrast under the same five window definitions.
c  The size-adjusted repertoire gap under four inference regimes, showing
   how much of the apparent precision is spatial pseudo-replication.

Every panel uses the conventions of the main text: the size covariate is
log(1 + peak congested extent in km) and the default clustering unit is the
2 km spatial cell.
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

from cle import paths

V7 = paths.WINDOW_DIR
V8 = paths.DYNAMICS_DIR
OUT = paths.FIG_DIR
COR, GRD = "#e07b39", "#3d8b4f"
DARK, PUB = "#1f2937", "#7c3aed"
TEXT_W_IN = 162 / 25.4   # SI text width, same geometry as the main text

RADII = ["0.3", "0.5", "0.8", "1.0"]
LABELS = ["footprint buffer\n(published)", "onset disc 0.3 km",
          "onset disc 0.5 km", "onset disc 0.8 km", "onset disc 1.0 km"]
SHORT = ["published\nbuffer", "0.3", "0.5", "0.8", "1.0"]


def main() -> None:
    paths.ensure(OUT)
    discs = json.loads((V8 / "dominance_on_discs.json").read_text())
    windows = json.loads((V7 / "exogenous_window_report.json").read_text())
    contrasts = json.loads((V8 / "dynamics_contrasts.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W_IN, TEXT_W_IN * 0.34),
                             dpi=600, width_ratios=[1.15, 1.0, 0.95])
    fig.subplots_adjust(left=0.145, right=0.965, top=0.86, bottom=0.28,
                        wspace=0.62)

    # a: dominance gap across window definitions
    ax = axes[0]
    published_gap = 100 * (
        discs["published"]["dominance_share"]["linear_corridor"]
        - discs["published"]["dominance_share"]["grid_like"])
    gaps = [published_gap] + [discs["discs"][f"disc_{r}km"]
                              ["gap_percentage_points"] for r in RADII]
    ys = np.arange(len(gaps))[::-1]
    for y, gap, label in zip(ys, gaps, LABELS):
        colour = PUB if label.startswith("footprint") else DARK
        ax.plot([0, gap], [y, y], color=colour, lw=2.0,
                solid_capstyle="butt")
        ax.scatter(gap, y, s=26, color=colour, edgecolor="white", zorder=3)
        ax.text(gap + 0.8, y, f"{gap:+.1f}", va="center", fontsize=6,
                color=colour)
    ax.axvline(0, color="#9ca3af", lw=0.9)
    ax.set_yticks(ys, LABELS, fontsize=6)
    ax.set_xlabel("corridor minus gridiron in active frames with\n"
                  "one dominant cluster (percentage points)", fontsize=6.5)
    ax.set_xlim(0, 24)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=6)
    ax.set_title("a", loc="left", fontsize=9, fontweight="bold")

    # b: repertoire under the same window definitions
    ax = axes[1]
    published_rep = contrasts["class_models"]["repertoire"][
        "unadjusted_means"]
    published_rep = {"linear_corridor": published_rep["corridor"],
                     "grid_like": published_rep["gridded"]}
    corridor = [published_rep["linear_corridor"]] + [
        windows[f"disc_{r}"]["repertoire"]["linear_corridor"] for r in RADII]
    gridded = [published_rep["grid_like"]] + [
        windows[f"disc_{r}"]["repertoire"]["grid_like"] for r in RADII]
    xs = np.arange(len(SHORT))
    ax.plot(xs, corridor, "o-", color=COR, lw=1.2, ms=3.4, label="corridor")
    ax.plot(xs, gridded, "s-", color=GRD, lw=1.2, ms=3.4, label="gridiron")
    ax.set_ylabel("distinct morphologies per event", fontsize=6.5)
    ax.set_ylim(1.5, 2.6)
    ax.set_xticks(xs, SHORT, fontsize=5.6)
    ax.set_xlabel("substrate window (onset-disc radius, km)",
                  fontsize=6.5)
    ax.tick_params(axis="y", labelsize=6)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("b", loc="left", fontsize=9, fontweight="bold")

    # c: inference regimes for the size-adjusted repertoire gap
    ax = axes[2]
    regimes = contrasts["repertoire_gap"]["regimes"]
    order = ["HC3", "day", "2 km cell", "spatial bootstrap"]
    ys = np.arange(len(order))[::-1]
    for y, name in zip(ys, order):
        term = regimes[name]
        lo, hi = term["ci"]
        colour = "#9ca3af" if name in ("HC3", "day") else DARK
        ax.plot([lo, hi], [y, y], color=colour, lw=1.8,
                solid_capstyle="round")
        ax.scatter(term["coef"], y, s=26, color=colour, edgecolor="white",
                   zorder=3)
    ax.axvline(0, color="#9ca3af", lw=0.9)
    ax.set_yticks(ys, [n.replace(" b", "\nb") for n in order], fontsize=6)
    ax.set_xlabel("size-adjusted repertoire gap,\n"
                  "gridiron minus corridor (states)", fontsize=6.5)
    ax.set_xlim(0, 1.25)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=6)
    ax.set_title("c", loc="left", fontsize=9, fontweight="bold")

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"figS7_identification.{ext}",
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("figS7 written; dominance gaps (pp):",
          [round(g, 1) for g in gaps])
    print("inference regimes:",
          {k: (round(regimes[k]["coef"], 3),
               [round(v, 3) for v in regimes[k]["ci"]]) for k in order})


if __name__ == "__main__":
    main()
