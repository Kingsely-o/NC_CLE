"""Supplementary Fig. 8: occupancy is not the channel behind the contrast.

a  Mean-active occupancy by structural class under the two denominators, the
   footprint buffer of the main analysis and a fixed 0.5 km disc anchored at
   the onset centroid. The classes separate under either one.
b  Whether occupancy predicts dominance once class is held fixed. This is
   what the concern rests on: a congested set that fills more of its
   substrate should form one component more readily inside every class, not
   only between classes.
c  The size-adjusted dominance contrast between corridor and gridiron
   networks, under adjustment for each denominator and under one-to-one
   matching on occupancy and peak extent.

Reads <CLE_OUT>/dynamics/occupancy_control.json and occupancy_matching.json.
"""
from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
import matplotlib.pyplot as plt
import numpy as np

from cle import paths

V8 = paths.DYNAMICS_DIR
OUT = paths.FIG_DIR

DISC, BUFFER = "#1f2937", "#9ca3af"
COR, GRD = "#e07b39", "#3d8b4f"
TEXT_W_IN = 162 / 25.4

# Ordered by median closedness, matching main-text Fig. 1c.
CLASSES = ["corridor", "radial", "mixed", "organic", "gridded"]
DENOMINATORS = [("occ_disc_0.5", "onset disc, 0.5 km", DISC),
                ("occ_buffer", "footprint buffer", BUFFER)]


def _panel_a(ax, control) -> None:
    medians = control["occupancy_profile"]["per_class_median"]
    xs = np.arange(len(CLASSES))
    for offset, (key, label, colour) in zip((-0.19, 0.19), DENOMINATORS):
        ax.bar(xs + offset, [medians[key][c] for c in CLASSES], width=0.36,
               color=colour, label=label, linewidth=0)
    ax.set_yscale("log")
    ax.set_ylabel("occupancy of the substrate\n(median over active frames)",
                  fontsize=6.4)
    ax.set_xticks(xs)
    ax.set_xticklabels(CLASSES, fontsize=6.2, rotation=30, ha="right")
    ax.set_yticks([0.01, 0.02, 0.05, 0.10, 0.20])
    ax.set_yticklabels(["0.01", "0.02", "0.05", "0.10", "0.20"])
    ax.minorticks_off()
    ax.tick_params(axis="y", labelsize=6.0)
    ax.legend(fontsize=5.6, frameon=False, loc="upper right",
              handlelength=1.0, borderaxespad=0.1)
    ax.set_title("a", loc="left", fontsize=8.5, fontweight="bold", pad=4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _panel_b(ax, control) -> None:
    # Both readings of the within-class channel, under the outcome-independent
    # disc: the raw rank correlation (mixed in sign) and the same correlation
    # partialled on log peak extent (positive in every class). The reversal is
    # the point of the panel: the raw reading is confounded by event size, so
    # the channel is real at fixed size and the argument against the concern
    # rests on matching, not on the channel's absence.
    rows = control["within_class_channel"]["within_class"]["occ_disc_0.5"]
    ys = np.arange(len(CLASSES))[::-1]
    readings = (("dominance_share", "rho", "p", "raw", BUFFER, 0.19),
                ("dominance_share", "partial_rho_given_size", "partial_p",
                 "given size", DISC, -0.19))
    def p_text(p: float) -> str:
        # exact p values in place of significance stars (journal statistics
        # policy)
        if p >= 0.001:
            return f"p = {p:.3f}".rstrip("0").rstrip(".")
        exp = int(np.floor(np.log10(p)))
        return f"p = {p / 10 ** exp:.0f}e{exp}"

    for outcome, field, p_field, label, colour, offset in readings:
        values = [rows[c][outcome][field] for c in CLASSES]
        pvals = [rows[c][outcome][p_field] for c in CLASSES]
        ax.barh(ys + offset, values, height=0.36, color=colour, label=label,
                linewidth=0)
        for y, value, p in zip(ys + offset, values, pvals):
            shift = 0.012 if value >= 0 else -0.012
            ax.text(value + shift, y, p_text(p), fontsize=4.6, va="center",
                    ha="left" if value >= 0 else "right", color=colour)
    ax.axvline(0.0, color="#111827", linewidth=0.7)
    ax.set_yticks(ys)
    ax.set_yticklabels(CLASSES, fontsize=6.2)
    ax.set_xlabel("rank correlation of occupancy\nwith dominance, within class",
                  fontsize=6.4)
    ax.tick_params(axis="x", labelsize=6.0)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.30, 0.50)
    # horizontal legend above the axes: inside the panel it collides with
    # a p annotation in every corner
    ax.legend(fontsize=5.6, frameon=False, loc="lower left",
              bbox_to_anchor=(0.18, 1.005), ncols=2,
              handlelength=1.0, borderaxespad=0.0, columnspacing=1.2)
    ax.set_title("b", loc="left", fontsize=8.5, fontweight="bold", pad=4)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def _panel_c(ax, matching) -> None:
    models = matching["bracketed_models"]["dominance_share"]
    rows = []
    for tag, label in (("baseline", "no occupancy term"),
                       ("disc denominator", "adjusted, onset disc"),
                       ("buffer denominator", "adjusted, buffer"),
                       ("both", "adjusted, both")):
        term = models[tag]["gridded_vs_corridor"]
        # Reported as the corridor advantage, so the sign is flipped.
        rows.append((label, -100 * term["coef"],
                     -100 * term["ci"][1], -100 * term["ci"][0], DISC))
    for tag, label in (("disc denominator", "matched, onset disc"),
                       ("buffer denominator", "matched, buffer")):
        term = matching["matched"][tag]["dominance_share"]
        rows.append((label, 100 * term["gap"], 100 * term["ci"][0],
                     100 * term["ci"][1], COR))

    ys = np.arange(len(rows))[::-1]
    for y, (_, point, low, high, colour) in zip(ys, rows):
        ax.plot([low, high], [y, y], color=colour, linewidth=1.1,
                solid_capstyle="round")
        ax.plot([point], [y], "o", color=colour, markersize=3.2)
    ax.axvline(0.0, color="#111827", linewidth=0.7)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.2)
    ax.set_xlabel("corridor advantage in dominance\n(percentage points)",
                  fontsize=6.4)
    ax.tick_params(axis="x", labelsize=6.0)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 34)
    ax.set_title("c", loc="left", fontsize=8.5, fontweight="bold", pad=4)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def main() -> None:
    paths.ensure(OUT)
    control = json.loads((V8 / "occupancy_control.json").read_text())
    matching = json.loads((V8 / "occupancy_matching.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W_IN, TEXT_W_IN * 0.36),
                             dpi=600, width_ratios=[1.0, 1.05, 1.15])
    fig.subplots_adjust(left=0.115, right=0.985, top=0.87, bottom=0.30,
                        wspace=0.74)
    _panel_a(axes[0], control)
    _panel_b(axes[1], control)
    _panel_c(axes[2], matching)

    for suffix in ("pdf", "png"):
        path = OUT / f"figS8_occupancy.{suffix}"
        fig.savefig(path, bbox_inches="tight")
        print("wrote", path)
    plt.close(fig)


if __name__ == "__main__":
    main()
