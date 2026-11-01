"""v8 pathway-cell drawing: mid-edge arrowheads and an unclipped S0.

Two author-directed changes to the Fig 6 cell convention, shared here so
Fig 6 and Fig 7b cannot drift:

* the arrowhead sits at the MIDDLE of each bezier edge (t = 0.5),
  tangent-aligned, where no node can occlude it; the curve itself is
  unchanged (bow 0.16 left of travel, width 0.45 + 1.7p)
* S0 is a grey square RESTING ON the baseline (bottom edge at y = 0)
  instead of centred on it and clipped by the axes; edges attach to the
  square's centre, so the first growth arrow visibly leaves the box
"""
from __future__ import annotations

import numpy as np

DARK = "#1f2937"
REC = "#d1495b"


def bezier_edge_mid(ax, p0, p1, color, ls, lw, ppx, ppy, bow=0.16):
    """Curved edge between two node centres, bowing left of travel in
    display space, with a tangent-aligned arrowhead at the curve's
    midpoint."""
    x0, y0 = p0
    x1, y1 = p1
    dxd, dyd = (x1 - x0) * ppx, (y1 - y0) * ppy
    length = float(np.hypot(dxd, dyd))
    if length < 1e-9:
        return
    nx, ny = -dyd / length, dxd / length
    cx = (x0 + x1) / 2 + nx * bow * length / ppx
    cy = (y0 + y1) / 2 + ny * bow * length / ppy
    t = np.linspace(0, 1, 200)
    bx = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1
    by = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1
    ax.plot(bx, by, color=color, ls=ls, lw=lw, zorder=2,
            solid_capstyle="round")
    # tangent at t = 0.5 in display space sets the marker angle
    tx = (cx - x0 + x1 - cx) * ppx          # = (x1 - x0) * ppx
    ty = (cy - y0 + y1 - cy) * ppy
    ang = np.degrees(np.arctan2(ty, tx))
    ax.plot(bx[100], by[100], marker=(3, 0, ang - 90), ms=2.2 + lw,
            color=color, zorder=3, linestyle="none")


def s0_offset(s0_area_pt2: float, cell_h_in: float, ymax: float) -> float:
    """Vertical centre of an S0 square whose bottom edge sits on the
    baseline, in data units."""
    side_pt = float(np.sqrt(s0_area_pt2))
    return (side_pt / 2.0) / (cell_h_in * 72.0) * ymax


def draw_s0(ax, x, y, s0_area_pt2, label_fs):
    ax.scatter([x], [y], s=s0_area_pt2, marker="s", facecolor="#f3f4f6",
               edgecolor="#6b7280", linewidth=0.8, zorder=4)
    ax.text(x, y, "S0", ha="center", va="center", fontsize=label_fs,
            fontweight="bold", color="#374151", zorder=5)
