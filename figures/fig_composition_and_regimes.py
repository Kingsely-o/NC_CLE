"""State composition and the class-by-regime pathway matrix.

Two figures, sharing the drawing machinery imported from
fig_regime_pathways.py so the two cannot drift:

  composition  (a) active-frame state occupancy per substrate class, and
               (b) both contrasts across deciles of substrate closedness
  regimes      the class-by-regime matrix of growth and recovery pathways,
               solid for growth and dashed for recovery

Class and state colours match the other figures.
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica",
                                          "DejaVu Sans"]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures.fig_regime_pathways import (  # noqa: E402
    CLASSES, DARK, REC, REGIME_TITLE, REGIMES, backbone, cell_data, draw_cell,
    event_regimes,
)

from cle import paths

ROW_ORDER = ["linear_corridor", "radial", "mixed_chaotic", "organic",
             "grid_like"]
ROWS = sorted(CLASSES, key=lambda t: ROW_ORDER.index(t[0]))

STATE = paths.STATE_DIR
OUT = paths.FIG_DIR
TEXT_W_IN = 162 / 25.4          # render at the printed width
STATES = [f"S{i}" for i in range(1, 6)]
SCOL = {"S1": matplotlib.colors.to_hex(plt.cm.viridis(0.88)),
        "S2": matplotlib.colors.to_hex(plt.cm.viridis(0.70)),
        "S3": matplotlib.colors.to_hex(plt.cm.viridis(0.50)),
        "S4": matplotlib.colors.to_hex(plt.cm.viridis(0.30)),
        "S5": matplotlib.colors.to_hex(plt.cm.viridis(0.10))}
ORDER = ["linear_corridor", "radial", "mixed_chaotic", "organic",
         "grid_like"]
NAME = {"linear_corridor": "Corridor", "radial": "Radial",
        "mixed_chaotic": "Mixed", "organic": "Organic",
        "grid_like": "Gridiron"}
MIN_N = 20
DOM_COL, REP_COL = "#7c3aed", "#b45309"


def load_frames() -> pd.DataFrame:
    ft = pd.read_csv(STATE / "frame_state_table.csv.gz",
                     usecols=["event_id", "day", "frame_index", "state",
                              "A", "phase", "peak_cov_km",
                              "dominant_substrate_type"])
    reg = event_regimes(ft)
    return ft.merge(reg.rename("regime"), left_on="event_id",
                    right_index=True)


def draw_stacks(ax, act: pd.DataFrame) -> None:
    """Panel a: active-frame state occupancy per class, stacked."""
    cls_counts = act.groupby("dominant_substrate_type")["event_id"].nunique()
    keep = [c for c in ORDER if cls_counts.get(c, 0) >= MIN_N]
    occ = (act[act["state"].isin(STATES)]
           .groupby("dominant_substrate_type")["state"]
           .value_counts(normalize=True).unstack(fill_value=0.0))
    xs = np.arange(len(keep))
    bottoms = np.zeros(len(keep))
    for st in STATES:
        vals = np.array([occ.loc[c, st] if c in occ.index else 0.0
                         for c in keep])
        ax.bar(xs, vals, bottom=bottoms, color=SCOL[st], width=0.62,
               label=st, edgecolor="white", linewidth=0.4)
        for x, v, b in zip(xs, vals, bottoms):
            if v >= 0.06:
                ax.text(x, b + v / 2, f"{v:.0%}", ha="center", va="center",
                        fontsize=5.6,
                        color="white" if st in ("S4", "S5") else "#1f2937")
        bottoms += vals
    ax.set_xticks(xs, [NAME[c] for c in keep], fontsize=6.5)
    ax.set_ylabel("share of active frames", fontsize=7)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=6, frameon=False, loc="upper left", ncols=5,
              bbox_to_anchor=(0.0, 1.13), handlelength=0.9,
              columnspacing=0.9, handletextpad=0.35)
    ax.set_title("a", loc="left", fontsize=9, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)


def draw_closedness(ax) -> None:
    """Panel b: both contrasts across closedness deciles."""
    events = pd.read_csv(paths.DYNAMICS_DIR / "event_dynamics_table.csv")
    # tributary is excluded from the class comparisons throughout, being too
    # rare to support one, so it is excluded from the deciles too
    events = events[events["dominant_substrate_type"] != "tributary"]
    events["decile"] = pd.qcut(events["alpha"], 10, labels=False)
    by_decile = events.groupby("decile").agg(
        alpha=("alpha", "median"),
        dominance=("dominance_share", "mean"),
        repertoire=("repertoire", "mean"))

    alpha = by_decile["alpha"].to_numpy()
    ax.plot(alpha, 100 * by_decile["dominance"].to_numpy(), "o-",
            color=DOM_COL, lw=1.3, ms=3.2)
    ax.set_xlabel(r"substrate closedness $\alpha$ (decile median)",
                  fontsize=7)
    ax.set_ylabel("active frames with one\ndominant cluster (%)",
                  fontsize=7, color=DOM_COL)
    ax.tick_params(axis="y", labelsize=6.5, colors=DOM_COL)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.set_ylim(35, 80)
    ax2 = ax.twinx()
    ax2.plot(alpha, by_decile["repertoire"].to_numpy(), "s--",
             color=REP_COL, lw=1.1, ms=3.0)
    ax2.set_ylabel("distinct morphologies\nper event", fontsize=7,
                   color=REP_COL)
    ax2.tick_params(axis="y", labelsize=6.5, colors=REP_COL)
    ax2.set_ylim(1.8, 2.9)
    for ax_ in (ax, ax2):
        ax_.spines["top"].set_visible(False)
    ax.set_title("b", loc="left", fontsize=9, fontweight="bold")
    print("fig5b dominance across deciles",
          round(100 * by_decile["dominance"].iloc[0], 1), "->",
          round(100 * by_decile["dominance"].iloc[-1], 1))


def fig5(ft: pd.DataFrame) -> None:
    act = ft[ft["A"] > 0]
    fig = plt.figure(figsize=(TEXT_W_IN, TEXT_W_IN * 0.40), dpi=600)
    gs = fig.add_gridspec(1, 2, width_ratios=[0.52, 0.48], wspace=0.52,
                          left=0.065, right=0.90, top=0.90, bottom=0.16)
    draw_stacks(fig.add_subplot(gs[0]), act)
    draw_closedness(fig.add_subplot(gs[1]))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig5_composition_closedness.{ext}",
                    facecolor="white")
    plt.close(fig)
    print("written fig5_composition_closedness", flush=True)


def fig6(ft: pd.DataFrame) -> None:
    fig_h_in = 150 / 25.4
    fig = plt.figure(figsize=(TEXT_W_IN, fig_h_in), dpi=200)
    gs = fig.add_gridspec(
        len(ROWS), len(REGIMES), hspace=0.42, wspace=0.13,
        left=0.075, right=0.99, top=0.925, bottom=0.055)
    cell_w = TEXT_W_IN * 0.90 / len(REGIMES)
    cell_h = fig_h_in * 0.85 / len(ROWS)
    for i, (cls, title, accent) in enumerate(ROWS):
        for j, regime in enumerate(REGIMES):
            axc = fig.add_subplot(gs[i, j])
            sub = ft[ft["dominant_substrate_type"] == cls]
            if regime != "All":
                sub = sub[sub["regime"] == regime]
            occ_c, prob, ent, ent_pr, p_exit, peak_km, n_ev = cell_data(sub)
            rise, fall = backbone(occ_c, prob, ent, ent_pr)
            draw_cell(axc, occ_c, rise, fall,
                      f"{title} | {REGIME_TITLE[regime]}",
                      f"n = {n_ev:,}   peak {peak_km:.1f} km   "
                      f"p(exit) {p_exit:.2f}",
                      accent, cell_w, cell_h, show_ylab=(j == 0),
                      show_xlab=(i == len(ROWS) - 1))
    fig.text(0.075, 0.968, "solid: growth", fontsize=6.5, color=DARK,
             fontweight="bold")
    fig.text(0.20, 0.968, "dashed: recovery", fontsize=6.5, color=REC,
             fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig6_regime_pathways.{ext}",
                    facecolor="white")
    plt.close(fig)
    print("written fig6_regime_pathways", flush=True)


if __name__ == "__main__":
    paths.ensure(OUT)
    frames = load_frames()
    fig5(frames)
    fig6(frames)
