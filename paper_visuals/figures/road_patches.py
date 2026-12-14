"""Road-network loading and patch drawing shared by Main Figs. 1 and 2.

load_graph() and draw_panel() are used by fig1_study_area.py and the Fig. 2
card scripts. Run on its own, this module renders candidate events per network
class, the step from which the five exemplars of Figs. 1 and 2 were chosen by
hand; that step needs the full-corpus frame table.

For every class this renders a set of real CLEs whose visited states match
the class's prominent set. Each candidate produces two ready-to-stack files:

  <class>/<event_id>_row.png      the lifecycle stitched into ONE row with
                                  no titles (S0 before, onset, each distinct
                                  state once at its most developed frame,
                                  S0 after)
  <class>/<event_id>_pathway.png  a one-dimensional pathway diagram matching
                                  the row: one node per distinct state on a
                                  single line at the panel centres, and the
                                  event's FULL run-compressed trajectory as
                                  edges. Growth-phase steps are solid dark
                                  arrows (forward on the baseline, arcs above
                                  when they double back), recovery-phase
                                  steps are dashed red arcs below that point
                                  back through the already-visited nodes, so
                                  the descent S4 -> S3 -> S2 -> S0 is drawn
                                  rather than collapsed into S4 -> S0.

Both files share the same width per panel, so stacking them aligns each
pathway node under its lifecycle panel. Candidates are restricted to events
whose trajectory is close to the ideal rise-then-fall (at most 2 extra runs
beyond one visit up and one retracing descent), so the diagram stays legible.
"""
from __future__ import annotations

import itertools
import os
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch
from scipy.spatial import cKDTree

PROJECT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "pipeline/state"))
import run_state_pipeline as rsp  # noqa: E402

STATE = pathlib.Path(os.environ.get("PAPER_VISUALS_STATE_DIR", PROJECT / "data"))
OUT = pathlib.Path(os.environ.get("PAPER_VISUALS_OUTPUT_DIR", PROJECT / "generated")) / "road_patches"

PROMINENT = {
    "linear_corridor": ["S2", "S3", "S4"],
    "radial": ["S1", "S2", "S3"],
    "mixed_chaotic": ["S2", "S3", "S4"],
    "grid_like": ["S2", "S3", "S4"],
    "organic": ["S2", "S3", "S4", "S5"],
}
# the events already used in the current fig1_materials rows, always included
REP = {
    "linear_corridor": "2026-05-07_00081",
    "radial": "2026-06-17_00070",
    "mixed_chaotic": "2026-06-11_00042",
    "grid_like": "2026-05-05_00076",
    "organic": "2026-05-19_00019",
}
N_PER_CLASS = 6
PANEL_IN = 2.2          # inches per lifecycle panel; shared by both files
# Line weights are set for the FINAL printed size. Each panel is a bitmap
# slice that ends up about 11.6 mm wide in the 3 by 2 card montage, a
# downscale of roughly 0.21 from this render, so a 5.0 pt stroke here is
# about 1.0 pt on paper and a 2.2 pt stroke about 0.45 pt.
GREY_LW = 2.2
RED_LW = 5.0
GREY = "#c7cdd4"
RED = "#d62728"
DARK = "#1f2937"
REC = "#d1495b"
FRAME_MINUTES = 5.0


def load_graph():
    sys.argv = ["fig1cand"]
    args = rsp.parse_args()
    args.frames_source = "raw"
    args.min_links = 10
    graph, v_ff = rsp.load_graph_vff()
    x, y, _, _ = rsp.projected_xy(graph)
    ridx = np.where(np.isfinite(v_ff) & (v_ff > 0))[0].astype(np.int32)
    tree = cKDTree(np.column_stack([x[ridx], y[ridx]]))
    neigh = rsp.build_link_neighbors(graph)
    return args, graph, v_ff, x, y, ridx, tree, neigh


GROWTH_PHASES = {"onset", "growth", "peak_plateau"}


def run_sequence(states: pd.Series) -> list[str]:
    """Consecutive-duplicate-compressed state sequence."""
    return [st for st, _ in itertools.groupby(states)]


def pick_candidates(ft: pd.DataFrame) -> dict[str, list[str]]:
    """Per class: events whose distinct visited states equal the prominent
    set AND whose run-compressed trajectory is close to the ideal
    rise-then-retrace (excess runs <= 2), preferring the modal visiting
    order and spreading across sizes."""
    act = ft[ft["A"] > 0].sort_values(["event_id", "frame_index"])
    rows = []
    for ev, g in act.groupby("event_id"):
        runs = run_sequence(g["state"])
        n_distinct = len(set(runs))
        rows.append({
            "event_id": ev,
            "cls": g["dominant_substrate_type"].iloc[0],
            "visited": tuple(dict.fromkeys(g["state"])),
            "excess": len(runs) - (2 * n_distinct - 1),
            "peak_A": float(g["A"].max()),
            "n_act": int(len(g)),
        })
    info = pd.DataFrame(rows)

    chosen: dict[str, list[str]] = {}
    for cls, prom in PROMINENT.items():
        pool = info[(info["cls"] == cls)
                    & (info["visited"].map(lambda v: set(v) == set(prom)))]
        if pool.empty:
            chosen[cls] = []
            continue
        clean = pool[pool["excess"] <= 2]
        if len(clean) < 3:
            clean = pool.sort_values("excess").head(N_PER_CLASS)
        modal = clean["visited"].mode().iloc[0]
        primary = (clean[clean["visited"] == modal]
                   .sort_values("peak_A", ascending=False))
        rest = (clean[clean["visited"] != modal]
                .sort_values("peak_A", ascending=False))
        take: list[str] = []
        if len(primary):
            idx = np.unique(np.linspace(0, len(primary) - 1,
                                        min(N_PER_CLASS, len(primary)))
                            .round().astype(int))
            take = list(primary["event_id"].iloc[idx])
        for ev in rest["event_id"]:
            if len(take) >= N_PER_CLASS:
                break
            take.append(ev)
        chosen[cls] = take
    return chosen


def lifecycle_stages(ev_rows: pd.DataFrame) -> tuple[list[dict], list[tuple]]:
    """Row stages (S0 before -> onset -> each distinct state once at its most
    developed frame -> S0 after) plus the pathway edge list.

    The edges are the event's FULL run-compressed trajectory, including the
    entry from S0 and the final return to S0, deduplicated by
    (from, to, phase-group). Each transition is classified growth or recovery
    by the pipeline's lifecycle phase of the frame it arrives at
    (onset/growth/peak_plateau count as growth), so the recovery descent back
    through already-visited states is kept instead of being collapsed."""
    ev_rows = ev_rows.sort_values("frame_index")
    act = ev_rows[ev_rows["A"] > 0]
    anch = ev_rows[ev_rows["is_anchor_zero"]]
    if act.empty:
        return [], []
    t0 = int(act["frame_index"].iloc[0])
    onset_state = str(act["state"].iloc[0])

    order: list[str] = []
    rep: dict[str, int] = {}
    for st, grp in act.groupby("state", sort=False):
        rep[st] = int(grp.loc[grp["A"].idxmax(), "frame_index"])
    for st in act["state"]:
        if st not in order:
            order.append(st)

    head = int(anch["frame_index"].min()) if not anch.empty else None
    tail = int(anch["frame_index"].max()) if not anch.empty else None

    stages = [{"kind": "before", "state": "S0", "t": head}]
    if rep[onset_state] != t0:
        stages.append({"kind": "onset", "state": onset_state, "t": t0})
    for st in order:
        stages.append({"kind": "state", "state": st, "t": rep[st]})
    stages.append({"kind": "after", "state": "S0", "t": tail})

    # run-compressed trajectory with the arrival frame's lifecycle phase
    runs = []  # (state, phase of first frame in the run)
    states = list(act["state"])
    phases = list(act["phase"])
    i = 0
    while i < len(states):
        j = i
        while j < len(states) and states[j] == states[i]:
            j += 1
        runs.append((states[i], phases[i]))
        i = j

    edges: list[tuple[str, str, str]] = []
    seen = set()

    def add(frm: str, to: str, ph: str):
        grp_ph = "growth" if ph in GROWTH_PHASES else "recovery"
        key = (frm, to, grp_ph)
        if key not in seen:
            seen.add(key)
            edges.append(key)

    add("S0", runs[0][0], runs[0][1])
    for (a, _), (b, ph_b) in zip(runs, runs[1:]):
        add(a, b, ph_b)
    add(runs[-1][0], "S0*", "recovery")   # S0* = the right-hand S0 node
    return stages, edges


def draw_panel(ax, segs, sub_links, red_links, xlim, ylim,
               grey_lw=None, red_lw=None):
    """Line weights default to the stitched-row values, which are set for
    a panel that will be downscaled into a card. A caller that draws at
    the final printed size passes its own, smaller weights."""
    ax.axis("off")
    ax.add_collection(LineCollection(
        segs[sub_links], colors=GREY,
        linewidths=GREY_LW if grey_lw is None else grey_lw, zorder=1))
    if len(red_links):
        ax.add_collection(LineCollection(
            segs[red_links], colors=RED,
            linewidths=RED_LW if red_lw is None else red_lw, zorder=3))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")


def render_row(cls, ep, stages, segs, sub, xlim, ylim):
    n = len(stages)
    fig, axes = plt.subplots(1, n, figsize=(PANEL_IN * n, PANEL_IN * 1.05),
                             dpi=200)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.02,
                        wspace=0.06)
    for ax, sg in zip(np.atleast_1d(axes), stages):
        t = sg["t"]
        red = (np.asarray(ep.by_t.get(int(t), []), dtype=np.int32)
               if t is not None else np.array([], dtype=np.int32))
        draw_panel(ax, segs, sub, red, xlim, ylim)
    cdir = OUT / cls
    cdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(cdir / f"{ep.event_id}_row.png", facecolor="white")
    plt.close(fig)


def curved_edge(ax, xa, xb, side, color, ls, lw, h, rx, ry,
                ppx_over_ppy):
    """Quadratic Bezier edge in DATA coordinates with apex exactly `h`
    above (side=+1) or below (side=-1) the baseline. matplotlib's arc3
    computes its offset in display space, so on these wide flat canvases
    it produces wildly deep arcs; drawing the curve explicitly keeps the
    geometry exact. The arrowhead is a rotated triangle placed where the
    curve exits the destination node (nodes are drawn on top with white
    faces and cover the curve ends)."""
    x0, x2 = float(xa), float(xb)
    cx, cy = (x0 + x2) / 2.0, side * 2.0 * h
    t = np.linspace(0.0, 1.0, 240)
    bx = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x2
    by = 2 * (1 - t) * t * cy
    ax.plot(bx, by, color=color, ls=ls, lw=lw, zorder=1,
            solid_capstyle="round")
    outside = ((bx - x2) / rx) ** 2 + (by / ry) ** 2 > 1.44
    if not outside.any():
        return
    ti = int(np.where(outside)[0].max())
    tx = 2 * (1 - t[ti]) * (cx - x0) + 2 * t[ti] * (x2 - cx)
    ty = 2 * (1 - t[ti]) * (cy - 0.0) + 2 * t[ti] * (0.0 - cy)
    ang = np.degrees(np.arctan2(ty, tx * ppx_over_ppy))
    ax.plot(bx[ti], by[ti], marker=(3, 0, ang - 90), ms=7 + 1.2 * lw,
            color=color, zorder=2, linestyle="none")


def render_pathway(cls, ev_id, stages, edges):
    """One-dimensional pathway matching the row: one node per distinct state
    at the centre of its most-developed panel (the onset panel shares its
    state's node), S0 nodes at both end panels. Every step of the event's
    run-compressed trajectory is drawn: growth steps solid dark (baseline
    when moving forward to the next node, arc above when doubling back),
    recovery steps dashed red arcs below, pointing back through the visited
    nodes and finally into the right-hand S0."""
    n = len(stages)
    xs: dict[str, float] = {}
    for i, sg in enumerate(stages):
        if sg["kind"] == "before":
            xs["S0"] = i + 0.5
        elif sg["kind"] == "after":
            xs["S0*"] = i + 0.5
        elif sg["kind"] == "state":
            xs[sg["state"]] = i + 0.5

    fig, ax = plt.subplots(figsize=(PANEL_IN * n, 1.9), dpi=200)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.97, bottom=0.03)
    ax.axis("off")
    ax.set_xlim(0, n)
    ax.set_ylim(-1.25, 1.25)
    ppx = (PANEL_IN * n * 0.99 * 72) / n
    ppy = (1.9 * 0.94 * 72) / 2.5
    r_pt = np.sqrt(1500) / 2.0
    rx, ry = r_pt / ppx, r_pt / ppy

    order = {st: k for k, st in enumerate(
        [s for s in xs if s not in ("S0", "S0*")])}
    for frm, to, ph in edges:
        if frm not in xs or to not in xs:
            continue
        xa, xb = xs[frm], xs[to]
        span = abs(xb - xa)
        h = min(0.95, 0.30 + 0.12 * span)
        if ph == "growth":
            forward_step = (to in order
                            and order.get(frm, -1) == order[to] - 1) \
                           or (frm == "S0" and order.get(to) == 0)
            if forward_step:
                ax.add_patch(FancyArrowPatch(
                    (xa, 0.0), (xb, 0.0), arrowstyle="-|>",
                    mutation_scale=16, lw=1.8, color=DARK,
                    shrinkA=19, shrinkB=19, zorder=2))
            else:
                curved_edge(ax, xa, xb, +1, DARK, "-", 1.4, h, rx, ry,
                            ppx / ppy)
        else:
            curved_edge(ax, xa, xb, -1, REC, "--", 1.5, h, rx, ry,
                        ppx / ppy)
    for st, x in xs.items():
        ax.scatter([x], [0.0], s=1500, facecolor="white", edgecolor=DARK,
                   linewidth=1.8, zorder=3)
        ax.text(x, 0.0, st.replace("S0*", "S0"), ha="center", va="center",
                fontsize=12, fontweight="bold", color="#111827", zorder=4)
    (OUT / cls).mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / cls / f"{ev_id}_pathway.png", facecolor="white")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ft = pd.read_csv(STATE / "frame_state_table.csv.gz",
                     usecols=["event_id", "frame_index", "state", "A",
                              "phase", "is_anchor_zero",
                              "dominant_substrate_type"])
    chosen = pick_candidates(ft)
    ev_cls = {ev: cls for cls, lst in chosen.items() for ev in lst}
    for cls, lst in chosen.items():
        print(f"{cls}: {len(lst)} candidates {lst}", flush=True)

    if "--pathways-only" in sys.argv:
        # regenerate the 1-D pathway files from the frame table alone,
        # leaving the reconstructed rows untouched
        for ev, cls in ev_cls.items():
            stages, edges = lifecycle_stages(ft[ft["event_id"] == ev])
            if stages:
                render_pathway(cls, ev, stages, edges)
        print(f"pathways redone for {len(ev_cls)} candidates", flush=True)
        return

    ctx = load_graph()
    args, graph, v_ff, x, y, ridx, tree, neigh = ctx
    segs = graph["segments"]

    meta_rows = []
    days = sorted({ev.split("_")[0] for ev in ev_cls})
    for di, day in enumerate(days, 1):
        want = {ev for ev in ev_cls if ev.startswith(day)}
        eps, _, _ = rsp.reconstruct_episodes([day], graph, v_ff,
                                             rsp.DEFAULT_RAW_FALLBACK, args,
                                             tree, ridx, neigh, x, y)
        found = {e.event_id: e for e in eps if e.event_id in want}
        for ev in sorted(want):
            ep = found.get(ev)
            if ep is None:
                print(f"  [{di}/{len(days)}] {ev}: NOT FOUND", flush=True)
                continue
            cls = ev_cls[ev]
            sub = rsp.substrate_for_footprint(ep.footprint_links,
                                              args.buffer_km, tree, ridx,
                                              neigh, x, y)
            ss = segs[sub]
            cx0, cx1 = ss[:, :, 0].min(), ss[:, :, 0].max()
            cy0, cy1 = ss[:, :, 1].min(), ss[:, :, 1].max()
            mx = 0.06 * (cx1 - cx0 + 1e-6)
            my = 0.06 * (cy1 - cy0 + 1e-6)
            stages, edges = lifecycle_stages(ft[ft["event_id"] == ev])
            if not stages:
                continue
            render_row(cls, ep, stages, segs, sub,
                       (cx0 - mx, cx1 + mx), (cy0 - my, cy1 + my))
            render_pathway(cls, ev, stages, edges)
            g = ft[(ft["event_id"] == ev) & (ft["A"] > 0)].sort_values(
                "frame_index")
            seq = "S0 -> " + " -> ".join(run_sequence(g["state"])) + " -> S0"
            n_act = int(len(g))
            meta_rows.append((cls, ev, seq, n_act * FRAME_MINUTES,
                              len(ep.footprint_links)))
            print(f"  [{di}/{len(days)}] {cls} {ev}: {seq}", flush=True)

    lines = [
        "# Fig 1 candidate CLEs (pick one per class)",
        "",
        "Per candidate: `<event>_row.png` is the lifecycle stitched into one",
        "row with no titles (S0 before, onset, each distinct state once at",
        "its most developed frame, S0 after). `<event>_pathway.png` is the",
        "matching one-dimensional pathway: one node per distinct state at",
        "the centre of its panel (the onset panel shares its state's node),",
        "with the event's full run-compressed trajectory as edges, each",
        "distinct step drawn once. Growth steps are solid dark (baseline",
        "forward, arc above when doubling back); recovery steps are dashed",
        "red arcs below, retracing the visited nodes into the right-hand S0,",
        "so a long tail like S4 -> S3 -> S2 -> S0 stays visible. Same width",
        "per panel, so the two files stack aligned.",
        "",
        "The Pathway column gives the full observed sequence (consecutive",
        "repeats collapsed). Candidates are limited to events with at most",
        "two runs beyond the ideal rise-then-retrace, so diagrams stay",
        "legible.",
        "",
        "| Class | Event | Pathway | Active time (min) | Footprint links |",
        "|---|---|---|---|---|",
    ]
    for cls, ev, seq, mins, nl in meta_rows:
        star = " *" if REP.get(cls) == ev else ""
        lines.append(f"| {cls}{star} | `{ev}` | {seq} | {mins:.0f} | {nl} |")
    lines += ["", "`*` marks the event used in the current fig1_materials",
              "row for that class."]
    (OUT / "README.md").write_text("\n".join(lines))
    print(f"done: {len(meta_rows)} candidates under {OUT}", flush=True)


if __name__ == "__main__":
    main()
