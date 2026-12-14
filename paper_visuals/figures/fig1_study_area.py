"""Main Fig. 1: study area, event locations and the five network classes.

a  Singapore's monitored road network with every CLE centroid coloured by
   the network class of the event's own local substrate.
b  One example road network per class: the segments within 0.8 km of the
   Fig 2 exemplar event's centroid.
c  Local network meshedness alpha of the event substrates by class, rows
   ordered by class median (ascending, top to bottom).

Layout: map on the left (legend along the bottom of the column), a
five-row block (class label, example, violin) on the right. Tributary is omitted throughout (6 of 8,947 events); that
and every other explanation lives in the caption, not on the figure.

The graph loader, lon/lat to km affine fit, cKDTree over segment midpoints
and 0.8 km patches around each exemplar come from road_patches.py. The complete signatures
CSV is supplied externally through PAPER_VISUALS_SIGNATURES.
"""
from __future__ import annotations

import importlib.util
import argparse
import os
import pathlib
import shutil

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica",
                                          "DejaVu Sans"]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

PROJECT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "cand", PROJECT / "figures/road_patches.py")
cand = importlib.util.module_from_spec(spec)

STATE = pathlib.Path(os.environ.get("PAPER_VISUALS_STATE_DIR", PROJECT / "data"))
OUT = pathlib.Path(os.environ.get("PAPER_VISUALS_OUTPUT_DIR", PROJECT / "generated")) / "fig1"
COPY_TO = pathlib.Path(os.environ.get("PAPER_VISUALS_EXPORT_DIR", PROJECT / "generated/export"))

# Display order is fixed by the class medians of alpha (ascending); main()
# recomputes the medians and asserts the data give this order.
CLASSES = [
    ("linear_corridor", "Corridor", "#e07b39"),
    ("radial", "Radial", "#3b6bb5"),
    ("mixed_chaotic", "Mixed", "#7b5cb8"),
    ("organic", "Organic", "#2a8a8c"),
    ("grid_like", "Gridded", "#3d8b4f"),
]
# Exemplar events shared with Fig 2 (one per class).
CARD_EVENTS = {
    "linear_corridor": "2026-06-05_00040",
    "radial": "2026-06-17_00070",
    "mixed_chaotic": "2026-04-30_00105",
    "organic": "2026-05-06_00009",
    "grid_like": "2026-05-09_00048",
}
PATCH_KM = 0.8
DARK = "#1f2937"
MUTED = "#4b5563"
ROAD_MAP = "#d5d9de"
ROAD_PATCH = "#8d959e"
RULE = "#d0d4d9"
FRAME = "#c8cdd4"
TEXT_W_IN = 162 / 25.4    # render at the printed width
FIG_H_IN = TEXT_W_IN * 0.52

# Optional cache of the projected segments (set FIG1_SEGMENT_CACHE to a .npz
# path) so layout iterations skip the one-minute graph load. The cache is
# built from cand.load_graph() on the first run and holds the same arrays.
CACHE = os.environ.get("FIG1_SEGMENT_CACHE")


def load_segments() -> np.ndarray:
    """Road segments in the pipeline's projected km frame, shape (n, 2, 2)."""
    if CACHE and pathlib.Path(CACHE).exists():
        segs = np.load(CACHE)["segs"]
        print(f"segments from cache {CACHE} ({len(segs):,})", flush=True)
        return segs
    spec.loader.exec_module(cand)
    ctx = cand.load_graph()
    args, graph, v_ff, x, y, ridx, tree, neigh = ctx
    segs_ll = graph["segments"]          # lon/lat
    mid_ll = segs_ll.mean(axis=1)
    # affine lon/lat -> the pipeline's projected km frame (equirectangular,
    # so the fit is exact); x/y from projected_xy are per-link midpoints
    ax_, bx_ = np.polyfit(mid_ll[:, 0], x, 1)
    ay_, by_ = np.polyfit(mid_ll[:, 1], y, 1)
    segs = np.empty_like(segs_ll)
    segs[:, :, 0] = segs_ll[:, :, 0] * ax_ + bx_
    segs[:, :, 1] = segs_ll[:, :, 1] * ay_ + by_
    mid = segs.mean(axis=1)
    resid = np.hypot(mid[:, 0] - x, mid[:, 1] - y)
    print(f"projection fit residual max {resid.max():.4f} km", flush=True)
    if CACHE:
        np.savez_compressed(CACHE, segs=segs)
    return segs


def load_signatures() -> pd.DataFrame:
    value = os.environ.get("PAPER_VISUALS_SIGNATURES")
    if not value:
        raise FileNotFoundError(
            "Fig. 1 requires the complete 8,947-event signature table, which is "
            "not distributed in this repository. Set PAPER_VISUALS_SIGNATURES "
            "to its external CSV path; a small sample cannot reproduce the paper figure."
        )
    sig = pd.read_csv(pathlib.Path(value).expanduser(),
                      usecols=["event_id", "centroid_x", "centroid_y",
                               "alpha", "dominant_substrate_type"])
    if len(sig) != 8947 or sig.event_id.nunique() != 8947:
        raise ValueError("Fig. 1 requires all 8,947 unique events; reduced samples are not valid paper inputs.")
    return sig[sig["dominant_substrate_type"] != "tributary"]


def check_order(sig: pd.DataFrame) -> list[tuple[str, str, str, int, float]]:
    """Classes sorted by median alpha; assert the fixed display order."""
    rows = []
    for key, name, colour in CLASSES:
        a = sig.loc[sig["dominant_substrate_type"] == key, "alpha"]
        rows.append((key, name, colour, int(len(a)), float(a.median())))
    by_median = sorted(rows, key=lambda r: r[4])
    assert [r[0] for r in by_median] == [c[0] for c in CLASSES], \
        [(r[1], round(r[4], 3)) for r in by_median]
    for _, name, _, n, med in by_median:
        print(f"{name:8s} n = {n:5d}  median alpha = {med:.3f}", flush=True)
    return by_median


def check_exemplars(sig: pd.DataFrame) -> None:
    cen = sig.set_index("event_id")
    for key, name, _ in CLASSES:
        ev = CARD_EVENTS[key]
        got = str(cen.loc[ev, "dominant_substrate_type"])
        assert got == key, f"{ev}: class {got}, row expects {key}"
        print(f"exemplar {name:8s} {ev}: class {got} OK", flush=True)


def draw_map(fig, rect, segs, sig) -> None:
    axm = fig.add_axes(rect)
    axm.add_collection(LineCollection(segs, colors=ROAD_MAP,
                                      linewidths=0.22, zorder=1))
    draw_order = ["organic", "grid_like", "mixed_chaotic",
                  "linear_corridor", "radial"]
    col = {c: a for c, _, a in CLASSES}
    for cls in draw_order:
        s = sig[sig["dominant_substrate_type"] == cls]
        axm.scatter(s["centroid_x"], s["centroid_y"], s=1.6,
                    color=col[cls], alpha=0.85, linewidths=0, zorder=2)
    mid = segs.mean(axis=1)
    axm.set_aspect("equal")
    axm.set_xlim(mid[:, 0].min() - 0.5, mid[:, 0].max() + 0.5)
    axm.set_ylim(mid[:, 1].min() - 0.5, mid[:, 1].max() + 0.5)
    axm.axis("off")
    x0, y0 = mid[:, 0].max() - 5.5, mid[:, 1].min() + 0.3
    axm.plot([x0, x0 + 5.0], [y0, y0], color=DARK, lw=1.1)
    axm.text(x0 + 2.5, y0 + 0.35, "5 km", ha="center", fontsize=6,
             color=DARK)
    return axm


def draw_legend(fig, rect, sig) -> None:
    """One row of five entries under the map, dots centred on the two-line
    labels; entries are packed from their measured text widths with a fixed
    gap and the row is centred under the map."""
    axl = fig.add_axes(rect)
    axl.axis("off")
    axl.set_xlim(0, 1)
    axl.set_ylim(0, 1)
    fig.canvas.draw()
    to_ax = axl.transAxes.inverted()
    dot_w, min_gap = 0.040, 0.030   # axes fractions: dot-to-text, entry gap
    k = len(CLASSES)
    for fontsize in (6.0, 5.8, 5.6, 5.4):
        labels, widths = [], []
        for key, name, _ in CLASSES:
            n = int((sig["dominant_substrate_type"] == key).sum())
            t = axl.text(0, 0.5, f"{name}\n(n = {n:,})", fontsize=fontsize,
                         color=DARK, ha="left", va="center",
                         linespacing=1.25)
            bb = t.get_window_extent().transformed(to_ax)
            labels.append(t)
            widths.append(bb.width)
        free = 1.0 - sum(widths) - k * dot_w
        if free >= (k - 1) * min_gap:
            break
        for t in labels:
            t.remove()
    gap = free / (k - 1)
    x = 0.0
    for t, w, (_, _, colour) in zip(labels, widths, CLASSES):
        axl.scatter([x], [0.5], s=22, color=colour, linewidths=0,
                    clip_on=False)
        t.set_x(x + dot_w)
        x += dot_w + w + gap
    print(f"legend fontsize {fontsize}, entry gap {gap:.3f}", flush=True)


def draw_examples(fig, gs, segs, sig) -> None:
    mid_tree = cKDTree(segs.mean(axis=1))
    cen = sig.set_index("event_id")
    for i, (key, name, colour) in enumerate(CLASSES):
        # column 1: class label and count
        axl = fig.add_subplot(gs[i, 0])
        axl.axis("off")
        n = int((sig["dominant_substrate_type"] == key).sum())
        axl.text(0.0, 0.60, name, transform=axl.transAxes, fontsize=7.5,
                 fontweight="bold", color=colour, ha="left", va="center")
        axl.text(0.0, 0.36, f"n = {n:,}", transform=axl.transAxes,
                 fontsize=6.5, color=MUTED, ha="left", va="center")
        # column 2: road segments within 0.8 km of the exemplar centroid
        ax = fig.add_subplot(gs[i, 1])
        ev = CARD_EVENTS[key]
        cx = float(cen.loc[ev, "centroid_x"])
        cy = float(cen.loc[ev, "centroid_y"])
        idx = mid_tree.query_ball_point([cx, cy], PATCH_KM)
        ax.add_collection(LineCollection(segs[idx], colors=ROAD_PATCH,
                                         linewidths=0.6, zorder=1))
        ax.set_xlim(cx - PATCH_KM, cx + PATCH_KM)
        ax.set_ylim(cy - PATCH_KM, cy + PATCH_KM)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(FRAME)
            sp.set_linewidth(0.5)


def draw_distributions(fig, gs, sig) -> float:
    axc = fig.add_subplot(gs[:, 2])
    axc.set_ylim(0, 1)
    tall = axc.get_position(fig)
    centres = []
    for i in range(len(CLASSES)):
        cell = gs[i, 2].get_position(fig)
        cy_fig = 0.5 * (cell.y0 + cell.y1)
        centres.append((cy_fig - tall.y0) / tall.height)
    pitch = abs(centres[0] - centres[1])
    data = [sig.loc[sig["dominant_substrate_type"] == key, "alpha"].to_numpy()
            for key, _, _ in CLASSES]
    vp = axc.violinplot(data, positions=centres, vert=False,
                        showextrema=False, widths=0.74 * pitch)
    for body, (_, _, colour) in zip(vp["bodies"], CLASSES):
        body.set_facecolor(colour)
        body.set_alpha(0.65)
        body.set_edgecolor("none")
        body.set_zorder(2)
    for d, c in zip(data, centres):
        med = float(np.median(d))
        axc.plot([med, med], [c - 0.3 * pitch, c + 0.3 * pitch], color=DARK,
                 lw=1.2, zorder=3, solid_capstyle="butt")
        axc.text(med, c + 0.40 * pitch, f"{med:.3f}", ha="center",
                 va="bottom", fontsize=6, color=DARK, zorder=4)
    for gx in (0.1, 0.2, 0.3, 0.4):
        axc.axvline(gx, color=RULE, lw=0.4, linestyle=(0, (2, 2)), zorder=0)
    xmax = max(float(d.max()) for d in data) * 1.02
    axc.set_xlim(0, xmax)
    axc.set_xticks(np.arange(0.0, 0.41, 0.1))
    axc.tick_params(axis="x", labelsize=6.5, length=2, pad=2)
    axc.set_xlabel("Local network meshedness, $\\alpha$", fontsize=7,
                   labelpad=2)
    axc.set_yticks([])
    axc.spines[["top", "right", "left"]].set_visible(False)
    axc.spines["bottom"].set_linewidth(0.6)
    return xmax


def distributions_only():
    """Render panel c from released event-level measurements, without GIS.

    This is a standalone panel export, not a replacement full Fig. 1.
    The original draw_distributions function is used unchanged.
    """
    sig = load_signatures()
    rows = check_order(sig)
    check_exemplars(sig)
    fig = plt.figure(figsize=(3.25, FIG_H_IN), dpi=600)
    gs = GridSpec(5, 3, width_ratios=[0.65, 0.01, 2.2], hspace=0.18,
                  wspace=0.06, left=0.04, right=0.98, top=0.885,
                  bottom=0.145, figure=fig)
    for i, (_, name, colour, n, _) in enumerate(rows):
        ax = fig.add_subplot(gs[i, 0])
        ax.axis("off")
        ax.text(0, 0.60, name, fontsize=7.5, fontweight="bold", color=colour)
        ax.text(0, 0.36, f"n = {n:,}", fontsize=6.5, color=MUTED)
    draw_distributions(fig, gs, sig)
    fig.text(0.04, 0.945, "c  Meshedness distributions", fontsize=7,
             fontweight="bold", color=DARK)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = OUT / f"fig1c_meshedness_distributions.{ext}"
        fig.savefig(path, facecolor="white", dpi=600)
        print(f"standalone panel c -> {path}", flush=True)
    plt.close(fig)


def main():
    sig = load_signatures()
    check_order(sig)
    check_exemplars(sig)
    segs = load_segments()

    fig = plt.figure(figsize=(TEXT_W_IN, FIG_H_IN), dpi=600)

    # geometry (figure fractions)
    map_left, map_right = 0.012, 0.500
    divider_x = 0.522
    gs = GridSpec(5, 3, width_ratios=[0.55, 0.70, 2.2], hspace=0.18,
                  wspace=0.12, left=0.548, right=0.985, top=0.885,
                  bottom=0.145, figure=fig)

    # map box height from the network's own aspect so the map fills the
    # column width; the legend runs along the bottom of the column, level
    # with the axis labels of panel c, and the map is centred between the
    # header and the legend (2026-10-27 layout: wider map column, shorter
    # figure, so the island is no longer dwarfed by the right block)
    mid = segs.mean(axis=1)
    w_km = mid[:, 0].max() - mid[:, 0].min() + 1.0
    h_km = mid[:, 1].max() - mid[:, 1].min() + 1.0
    map_w = map_right - map_left
    map_h = map_w * TEXT_W_IN * (h_km / w_km) / FIG_H_IN
    leg_h, leg_bottom = 0.09, 0.045
    map_bottom = (0.92 + leg_bottom + leg_h) / 2 - map_h / 2
    draw_map(fig, [map_left, map_bottom, map_w, map_h], segs, sig)
    draw_legend(fig, [map_left + 0.004, leg_bottom,
                      divider_x - 0.016 - map_left - 0.004, leg_h], sig)
    draw_examples(fig, gs, segs, sig)
    xmax = draw_distributions(fig, gs, sig)
    print(f"xlim used: (0, {xmax:.4f})", flush=True)

    fig.add_artist(Line2D([divider_x, divider_x], [0.03, 0.97],
                          transform=fig.transFigure, color=RULE, lw=0.5))

    # headers on one line at the top
    head_y = 0.945
    lab_cell = gs[0, 0].get_position(fig)
    di_cell = gs[0, 2].get_position(fig)
    for letter, title, x in (("a", "Event locations", map_left + 0.005),
                             ("b", "Network examples", lab_cell.x0),
                             ("c", "Meshedness distributions",
                              di_cell.x0 - 0.005)):
        t = fig.text(x, head_y, letter, fontsize=9, fontweight="bold",
                     color=DARK, ha="left", va="center")
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(fig.transFigure.inverted())
        fig.text(bb.x1 + 0.010, head_y, title, fontsize=7,
                 fontweight="bold", color=DARK, ha="left", va="center")

    OUT.mkdir(parents=True, exist_ok=True)
    COPY_TO.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = OUT / f"fig1_study_area.{ext}"
        fig.savefig(path, facecolor="white", dpi=600)
        shutil.copy2(path, COPY_TO / path.name)
        print(f"fig1 -> {path} (copied to {COPY_TO / path.name})",
              flush=True)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distributions-only", action="store_true",
                        help="render panel c from released data; no road graph required")
    args = parser.parse_args()
    if args.distributions_only:
        distributions_only()
    else:
        main()
