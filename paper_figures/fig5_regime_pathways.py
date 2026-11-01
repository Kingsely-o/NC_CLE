"""Reproduce manuscript Fig. 5: network class by timing-regime pathways.

The 20-panel layout, state shares, selection rule, node conventions and
frozen edge routing are retained from the manuscript builder
(former working figure number 6). Congested-state heights use active-frame
shares; S0 is an operational baseline anchor. Off-pathway displayed states
have dotted outlines. Every edge route is exported for inspection.
The available v11 search source has a small revision drift from the frozen
manuscript routes. Use --recompute-routes to run that source and write a
separate, explicitly named candidate; the default reproduces frozen routes.
Set SINGAPORE_DATA_ROOT to supply the complete, undistributed frame input.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica",
                                          "DejaVu Sans"]
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402

from helpers.singapore_input import require_full_state_table  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "helpers"))
from pathway_data import (  # noqa: E402
    ALL6, CLASSES, DRAW_FLOOR, REGIME_TITLE, REGIMES, STATES,
    backbone, cell_data, event_regimes)
from edges_v8 import DARK, REC, draw_s0, s0_offset  # noqa: E402
from edges_v11 import draw_edge  # noqa: E402
from route_v11 import Edge, Geom, route_cell  # noqa: E402
from frozen_routes import FrozenRoutes  # noqa: E402

OUT = HERE / "output"
# class display names of the manuscript (2026-10-27); the v6 module that
# supplies CLASSES is read-only, so the two retired titles are remapped here
_RENAME = {"Linear corridor": "Corridor", "Gridiron": "Gridded"}
CLASSES = [(k, _RENAME.get(t, t), c) for k, t, c in CLASSES]
ROW_ORDER = ["linear_corridor", "radial", "mixed_chaotic", "organic",
             "grid_like"]
ROWS = sorted(CLASSES, key=lambda t: ROW_ORDER.index(t[0]))
TEXT_W_IN = 162 / 25.4
YMAX = 0.88
NODE_S = 86.0
# dotted outline of off-pathway nodes: short marks so the ring cannot be
# confused with the long-dash red recovery edges that may pass behind it
OFF_PATH_DASH = (0, (1.0, 0.9))
S0_S = 150.0
NODE_LW = 0.9
S0_LW = 0.8


def cell_geom(ax, node_pos, drawn, ppx, ppy):
    """Geometry the router needs, on the real axes transform in points."""
    k = 72.0 / ax.figure.dpi
    bb = ax.bbox
    return Geom(pos={s: node_pos(s) for s in ALL6}, drawn=frozenset(drawn),
                to_pt=lambda a: ax.transData.transform(a) * k,
                ppx=ppx, ppy=ppy,
                node_r=np.sqrt(NODE_S) / 2 + NODE_LW / 2,
                s0_half=np.sqrt(S0_S) / 2 + S0_LW / 2,
                box=(bb.x0 * k, bb.y0 * k, bb.x1 * k, bb.y1 * k))


def draw_cell(ax, occ, rise, fall, header, sub_header, accent,
              cell_w, cell_h, show_ylab, show_xlab=True, frozen_routes=None):
    xs = {s: float(i) for i, s in enumerate(ALL6)}
    ax.set_xlim(-0.6, 5.6)
    ax.set_ylim(0, YMAX)
    if show_xlab:
        ax.set_xticks(range(6), ALL6, fontsize=5.4)
    else:
        ax.set_xticks(range(6), [""] * 6)
    ax.tick_params(axis="y", labelsize=5.4, length=2, pad=1.5)
    ax.tick_params(axis="x", length=2, pad=1.5)
    ax.spines[["top", "right"]].set_visible(False)
    if show_ylab:
        ax.set_ylabel("share of active frames", fontsize=6)
    ppx = cell_w * 72 / 6.2
    ppy = cell_h * 72 / YMAX
    y_s0 = s0_offset(S0_S, cell_h, YMAX)

    def node_pos(st):
        # S0 is not a learned state and its share is on a different base;
        # it rests on the baseline rather than taking a height.
        return (xs[st], y_s0) if st == "S0" else (xs[st],
                                                  min(occ[st], 0.82))

    drawn = {s for s in STATES if occ[s] >= DRAW_FLOOR}
    drawn |= {t for _, t, _ in rise} | {t for _, t, _ in fall}
    drawn.discard("S0")
    edges = ([Edge(f, t, 0.45 + 1.7 * pr, "F") for f, t, pr in rise]
             + [Edge(f, t, 0.45 + 1.7 * pr, "R") for f, t, pr in fall])
    routes = (frozen_routes.for_cell(header, edges) if frozen_routes is not None
              else route_cell(edges, cell_geom(ax, node_pos, drawn, ppx, ppy)))
    for e, r in zip(edges, routes):
        color, ls = (DARK, "-") if e.kind == "F" else (REC, "--")
        draw_edge(ax, node_pos(e.frm), node_pos(e.to), color, ls, e.lw,
                  ppx, ppy, bow=r.bow, arrow_idx=r.arrow_idx)
    ax.axhline(0.0, color="#d1d5db", lw=0.6, zorder=1)

    # states on either modal pathway keep a solid outline; displayed states
    # on neither pathway (shown for their share) get a dotted one
    on_path = {s for e in rise + fall for s in e[:2]} - {"S0"}
    for st in ALL6:
        x, y = node_pos(st)
        if st == "S0":
            draw_s0(ax, x, y, S0_S, 4.4)
            continue
        if st not in drawn:
            continue
        ax.scatter([x], [y], s=NODE_S, facecolor="white",
                   edgecolor=accent, linewidth=0.9, zorder=4,
                   linestyle="-" if st in on_path else OFF_PATH_DASH)
        ax.text(x, y, st, ha="center", va="center", fontsize=4.4,
                fontweight="bold", color="#111827", zorder=5)
    ax.set_title(header, fontsize=5.8,
                 fontweight="bold", color=accent, pad=2.5)
    return list(zip(edges, routes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute-routes", action="store_true",
                        help="Run available v11 search; save separate candidate outputs")
    args = parser.parse_args()
    state_table = require_full_state_table()
    suffix = "_recomputed" if args.recompute_routes else ""
    frozen_routes = None
    if not args.recompute_routes:
        expected_cells = {f"{title} | {REGIME_TITLE[regime]}"
                          for _, title, _ in ROWS for regime in REGIMES}
        frozen_routes = FrozenRoutes(
            pd.read_csv(HERE / "data/fig5_routing_reference.csv"), expected_cells)
    ft = pd.read_csv(state_table,
                     usecols=["event_id", "day", "frame_index", "state",
                              "A", "phase", "peak_cov_km",
                              "dominant_substrate_type"])
    reg = event_regimes(ft)
    ft = ft.merge(reg.rename("regime"), left_on="event_id",
                  right_index=True)

    fig_h = 150 / 25.4
    fig = plt.figure(figsize=(TEXT_W_IN, fig_h), dpi=200)
    gs = fig.add_gridspec(len(ROWS), len(REGIMES), hspace=0.42,
                          wspace=0.13, left=0.075, right=0.99, top=0.925,
                          bottom=0.055)
    cell_w = TEXT_W_IN * 0.90 / len(REGIMES)
    cell_h = fig_h * 0.85 / len(ROWS)
    log = []
    cell_summary = {}
    for i, (cls, title, accent) in enumerate(ROWS):
        for j, regime in enumerate(REGIMES):
            sub = ft[ft["dominant_substrate_type"] == cls]
            if regime != "All":
                sub = sub[sub["regime"] == regime]
            occ, prob, ent, ent_pr, p_exit, peak_km, n_ev = cell_data(sub)
            rise, fall = backbone(occ, prob, ent, ent_pr)
            cell_summary[f"{cls}|{regime}"] = {
                "n_events": n_ev, "median_peak_length_km": peak_km,
                "direct_exit_probability": p_exit,
                "occupancy": occ, "formation_pathway": rise,
                "recovery_pathway": fall,
            }
            header = f"{title} | {REGIME_TITLE[regime]}"
            routed = draw_cell(fig.add_subplot(gs[i, j]), occ, rise, fall,
                               header,
                               f"n = {n_ev:,}   peak {peak_km:.1f} km   "
                               f"p(exit) {p_exit:.2f}",
                               accent, cell_w, cell_h, show_ylab=(j == 0),
                               show_xlab=(i == len(ROWS) - 1),
                               frozen_routes=frozen_routes)
            log += [{"cell": header, "edge": f"{e.kind}:{e.frm}->{e.to}",
                     "bow": r.bow, "arrow_idx": r.arrow_idx,
                     "clearance_pt": round(r.clear, 2),
                     "reroute_reason": r.reason} for e, r in routed]

    if frozen_routes is not None:
        frozen_routes.validate_complete()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig5_regime_pathways{suffix}.{ext}", facecolor="white")
    plt.close(fig)
    pd.DataFrame(log).to_csv(OUT / f"fig5_routing{suffix}.csv", index=False)
    (OUT / f"fig5_cell_summary{suffix}.json").write_text(
        json.dumps(cell_summary, indent=2) + "\n")
    (OUT / f"fig5_route_mode{suffix}.json").write_text(json.dumps({
        "mode": "recomputed_v11_candidate" if args.recompute_routes
                else "frozen_manuscript_routes",
        "n_routes": len(log),
        "edge_identity_validation": not args.recompute_routes,
    }, indent=2) + "\n")
    print("written", OUT / f"fig5_regime_pathways{suffix}.png", flush=True)


if __name__ == "__main__":
    main()
