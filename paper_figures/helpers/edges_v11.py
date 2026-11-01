"""v11 edge geometry for the regime-pathway cells.

The v8 edge (figures/v8/edges_v8.py) with two free parameters, so an edge
can be routed around a node it does not connect and its arrowhead can be
kept off every node:

* ``bow``: signed bow of the quadratic bezier, left of travel when
  positive (v8 always used 0.16);
* ``arrow_idx``: sample index of the arrowhead on the 200-point curve
  (v8 always used index 100, the middle).

With ``bow=BASE_BOW`` and ``arrow_idx=MID_INDEX`` ``draw_edge`` issues
exactly the same drawing calls as ``edges_v8.bezier_edge_mid``, so edges
that need no rerouting are unchanged.
"""
from __future__ import annotations

import numpy as np

N_SAMPLES = 200
MID_INDEX = 100
BASE_BOW = 0.16


def control_point(p0, p1, ppx, ppy, bow):
    """Bezier control point bowing ``bow`` x chord length left of travel,
    measured in display space (same formula as v8)."""
    x0, y0 = p0
    x1, y1 = p1
    dxd, dyd = (x1 - x0) * ppx, (y1 - y0) * ppy
    length = float(np.hypot(dxd, dyd))
    nx, ny = -dyd / length, dxd / length
    return ((x0 + x1) / 2 + nx * bow * length / ppx,
            (y0 + y1) / 2 + ny * bow * length / ppy)


def curve(p0, p1, ppx, ppy, bow):
    """200 samples of the quadratic bezier in data coordinates, plus its
    control point."""
    x0, y0 = p0
    x1, y1 = p1
    cx, cy = control_point(p0, p1, ppx, ppy, bow)
    t = np.linspace(0, 1, N_SAMPLES)
    bx = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1
    by = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1
    return bx, by, (cx, cy)


def arrow_angle(p0, p1, ctrl, ppx, ppy, arrow_idx):
    """Display-space tangent angle (degrees) at the arrowhead sample."""
    x0, y0 = p0
    x1, y1 = p1
    cx, cy = ctrl
    if arrow_idx == MID_INDEX:
        # v8 convention: tangent at t = 0.5, written exactly as in v8
        tx = (cx - x0 + x1 - cx) * ppx
        ty = (cy - y0 + y1 - cy) * ppy
    else:
        t = arrow_idx / (N_SAMPLES - 1)
        tx = (2 * (1 - t) * (cx - x0) + 2 * t * (x1 - cx)) * ppx
        ty = (2 * (1 - t) * (cy - y0) + 2 * t * (y1 - cy)) * ppy
    return float(np.degrees(np.arctan2(ty, tx)))


def arrow_size(lw):
    """Marker size (pt) of the arrowhead for an edge of width ``lw``."""
    return 2.2 + lw


def draw_edge(ax, p0, p1, color, ls, lw, ppx, ppy,
              bow=BASE_BOW, arrow_idx=MID_INDEX):
    """Draw one pathway edge with its tangent-aligned arrowhead."""
    x0, y0 = p0
    x1, y1 = p1
    if float(np.hypot((x1 - x0) * ppx, (y1 - y0) * ppy)) < 1e-9:
        return
    bx, by, ctrl = curve(p0, p1, ppx, ppy, bow)
    ax.plot(bx, by, color=color, ls=ls, lw=lw, zorder=2,
            solid_capstyle="round")
    ang = arrow_angle(p0, p1, ctrl, ppx, ppy, arrow_idx)
    ax.plot(bx[arrow_idx], by[arrow_idx], marker=(3, 0, ang - 90),
            ms=arrow_size(lw), color=color, zorder=3, linestyle="none")
