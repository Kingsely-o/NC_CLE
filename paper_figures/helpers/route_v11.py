"""Collision-aware routing of the regime-pathway edges (v11, 2026-10-30).

An edge is rerouted only when, at the v8 bow, it passes behind or touches
a node it does not connect, or its middle arrowhead is covered by a node.
For those edges the bow is chosen from a grid so that the curve clears
every node it does not connect by GAP_PT, stays inside the panel, does not
run along another edge, and the arrowhead is fully visible. All other
edges keep the v8 bow and the middle arrowhead, so they are unchanged.

All distances are in points, measured on the real axes transform.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from arrowhead_v11 import point_dist, poly_gap, square, triangle
from edges_v11 import BASE_BOW, MID_INDEX, arrow_angle, arrow_size, curve

GAP_PT = 1.2          # white gap kept between an edge and a node it skips
ARROW_GAP_PT = 0.4    # white gap kept between an arrowhead and any node
ARROW_SEP_PT = 0.5    # white gap kept between two arrowheads
BASELINE_PT = 0.8     # gap kept between an edge and the panel baseline
SEP_PT = 1.5          # edges closer than this beyond their widths touch
RUN_CAP_PT = 12.0     # longest allowed touching run of a rerouted edge
SHARED_EXCL_PT = 3.0  # runs this close to a node both edges share are fine
LENS_MIN = 0.20       # min summed bow of a formation/recovery pair joining
                      # the same two states (v8 pair: 0.16 + 0.16 = 0.32)
BOW_GRID = np.round(np.arange(-0.70, 0.7001, 0.02), 2)
ARROW_IDX = (100, 90, 110, 80, 120, 70, 130, 60, 140)
TOP_COMBOS = 60


@dataclass(frozen=True)
class Edge:
    frm: str
    to: str
    lw: float
    kind: str          # "F" formation or "R" recovery


@dataclass(frozen=True)
class Geom:
    pos: dict          # state -> data (x, y)
    drawn: frozenset   # congested states drawn in the cell
    to_pt: object      # callable: (n, 2) data array -> (n, 2) points
    ppx: float
    ppy: float
    node_r: float      # outer radius of a congested node ring, pt
    s0_half: float     # outer half side of the S0 square, pt
    box: tuple         # panel (x0, y0, x1, y1) in pt


@dataclass(frozen=True)
class Cand:
    bow: float
    pts: np.ndarray    # (200, 2) curve samples in pt
    ctrl: tuple        # bezier control point, data coordinates
    clear: float       # min white gap to nodes the edge does not connect
    inside: bool       # stays inside the panel and off the baseline


@dataclass(frozen=True)
class Route:
    bow: float
    arrow_idx: int
    clear: float
    reason: str        # why the edge was rerouted ("" when unchanged)


def footprints(geom):
    """state -> (centre_pt, shape, size) for every node drawn in the cell."""
    def centre(s):
        return geom.to_pt(np.array([geom.pos[s]], dtype=float))[0]
    fps = {"S0": (centre("S0"), "box", geom.s0_half)}
    fps.update({s: (centre(s), "disc", geom.node_r) for s in geom.drawn})
    return fps


def gap(pts, fp):
    """Signed distance of each point to a node outline (negative inside)."""
    c, shape, size = fp
    if shape == "disc":
        return np.hypot(*(pts - c).T) - size
    d = np.abs(pts - c) - size
    outside = np.hypot(np.clip(d[:, 0], 0, None), np.clip(d[:, 1], 0, None))
    return outside + np.minimum(d.max(axis=1), 0)


def _inside(pts, edge, fps, box):
    free = (gap(pts, fps[edge.frm]) > 0) & (gap(pts, fps[edge.to]) > 0)
    p, hw = pts[free], edge.lw / 2
    x0, y0, x1, y1 = box
    return bool(np.all((p[:, 0] >= x0 + hw) & (p[:, 0] <= x1 - hw)
                       & (p[:, 1] >= y0 + hw + BASELINE_PT)
                       & (p[:, 1] <= y1 - hw)))


def candidate(edge, bow, geom, fps):
    bx, by, ctrl = curve(geom.pos[edge.frm], geom.pos[edge.to],
                         geom.ppx, geom.ppy, bow)
    pts = geom.to_pt(np.column_stack([bx, by]))
    skipped = [fp for s, fp in fps.items() if s not in (edge.frm, edge.to)]
    clear = min((float(gap(pts, fp).min()) for fp in skipped),
                default=np.inf) - edge.lw / 2
    return Cand(float(bow), pts, ctrl, clear,
                _inside(pts, edge, fps, geom.box))


def head_shape(edge, cand, idx, geom):
    """Visible arrowhead triangle (pt) of an edge drawn with ``cand``."""
    ang = arrow_angle(geom.pos[edge.frm], geom.pos[edge.to], cand.ctrl,
                      geom.ppx, geom.ppy, idx)
    return triangle(cand.pts[idx], ang, arrow_size(edge.lw))


def node_gap(tri, fp):
    """White gap between an arrowhead triangle and a node outline."""
    c, shape, size = fp
    if shape == "disc":
        return point_dist(c, tri) - size
    return poly_gap(tri, square(c, size))


def arrow_ok(tri, fps, box, placed):
    """Arrowhead triangle clears every node, the panel edge and the
    arrowheads already placed."""
    if any(node_gap(tri, fp) < ARROW_GAP_PT for fp in fps.values()):
        return False
    x0, y0, x1, y1 = box
    if not np.all((tri[:, 0] >= x0) & (tri[:, 0] <= x1)
                  & (tri[:, 1] >= y0) & (tri[:, 1] <= y1)):
        return False
    return all(poly_gap(tri, q) >= ARROW_SEP_PT for q in placed)


def run_length(ci, ei, cj, ej, fps):
    """Length (pt) along which two edges touch, away from shared nodes."""
    def one_way(a, ea, b):
        d = np.hypot(a.pts[:, None, 0] - b.pts[None, :, 0],
                     a.pts[:, None, 1] - b.pts[None, :, 1]).min(axis=1)
        close = d < (ei.lw + ej.lw) / 2 + SEP_PT
        for s in {ei.frm, ei.to} & {ej.frm, ej.to}:
            close &= gap(a.pts, fps[s]) > SHARED_EXCL_PT
        seg = np.hypot(*np.diff(a.pts, axis=0).T)
        return float(seg[close[:-1] & close[1:]].sum())
    return max(one_way(ci, ei, cj), one_way(cj, ej, ci))


# ---------------------------------------------------------------- search

def is_base(bow):
    return abs(bow - BASE_BOW) < 1e-9


def unary_cost(cand, required):
    """Cost of drawing an edge with this candidate; 0 when unchanged."""
    if is_base(cand.bow):
        return 0.0
    weight, fixed = (1.0, 0.1) if required else (3.0, 0.3)
    cost = fixed + weight * abs(cand.bow - BASE_BOW)
    if abs(cand.bow) < 0.06:
        cost += 0.10                      # nearly straight edge
    if abs(cand.bow) > 0.45:
        cost += abs(cand.bow) - 0.45      # loopy edge
    if cand.bow < 0:
        cost += 0.05                      # bows right of travel
    return cost + 0.05 * max(0.0, 2.5 - cand.clear)


def lens_ok(ci, ei, cj, ej):
    """A formation edge A->B and a recovery edge B->A keep the v8 lens:
    formation on the outside (left of its travel), recovery inside, and
    the two arcs apart by at least LENS_MIN in summed bow."""
    if (ei.frm, ei.to) != (ej.to, ej.frm) or ei.kind == ej.kind:
        return True
    return ci.bow + cj.bow >= LENS_MIN - 1e-9


def pair_cost(ci, ei, cj, ej, fps):
    if is_base(ci.bow) and is_base(cj.bow):
        return 0.0                        # both as in v10
    if not lens_ok(ci, ei, cj, ej):
        return np.inf
    run = run_length(ci, ei, cj, ej, fps)
    return np.inf if run > RUN_CAP_PT else 0.02 * run


def reason(edge, cand, fps, geom, earlier_heads):
    """Why an edge must be rerouted at the v8 bow ('' if it need not).
    ``earlier_heads``: v8 arrowheads of the edges listed before this one."""
    parts = []
    for s, fp in sorted(fps.items()):
        if s in (edge.frm, edge.to):
            continue
        g = float(gap(cand.pts, fp).min()) - edge.lw / 2
        if g < 0:
            parts.append(f"behind {s}")
        elif g < GAP_PT:
            parts.append(f"grazes {s}")
    # an existing arrowhead is fixed only when it is actually covered by a
    # node or touches another arrowhead; one that is close but clear stays
    tri = head_shape(edge, cand, MID_INDEX, geom)
    parts += [f"arrowhead under {s}" for s, fp in sorted(fps.items())
              if node_gap(tri, fp) <= 0]
    if any(poly_gap(tri, q) <= 0 for q in earlier_heads):
        parts.append("arrowhead touches another arrowhead")
    return "; ".join(parts)


def arrow_only(why):
    """True when every reason concerns the arrowhead, not the curve."""
    return bool(why) and all(r.startswith("arrowhead")
                             for r in why.split("; "))


def _on_other_edge(tri, j, edges, cands):
    return sum(min(point_dist(p, tri) for p in cands[m].pts[::4])
               < edges[m].lw / 2
               for m in range(len(edges)) if m != j)


def _head_options(j, edges, cands, geom, fps, fixed_heads):
    """(penalty, sample, triangle) for every visible arrowhead position of
    edge j, given the arrowheads that cannot move."""
    out = []
    for n in ARROW_IDX:
        tri = head_shape(edges[j], cands[j], n, geom)
        if arrow_ok(tri, fps, geom.box, fixed_heads):
            pen = (0.5 * abs(n - MID_INDEX) / (len(cands[j].pts) - 1)
                   + 0.2 * _on_other_edge(tri, j, edges, cands))
            out.append((pen, n, tri))
    return out


def place_arrows(edges, cands, geom, fps, free):
    """Arrowhead sample per edge. Edges outside ``free`` keep the middle
    arrowhead (as in v10); arrowheads of free edges are placed jointly at
    the visible positions with the least total displacement. None if some
    arrowhead cannot be shown."""
    free = sorted(free)
    # arrowheads of edges that are not being changed stay exactly as in
    # v10; only arrowheads placed anew must keep the safety margins
    fixed_heads = [head_shape(edges[j], cands[j], MID_INDEX, geom)
                   for j in range(len(edges)) if j not in free]
    opts = [_head_options(j, edges, cands, geom, fps, fixed_heads)
            for j in free]
    if any(not o for o in opts):
        return None
    sep = {(a, b): np.array([[poly_gap(x[2], y[2]) >= ARROW_SEP_PT
                              for y in opts[b]] for x in opts[a]])
           for a, b in itertools.combinations(range(len(free)), 2)}
    best = None
    for pick in itertools.product(*(range(len(o)) for o in opts)):
        pen = sum(opts[a][n][0] for a, n in enumerate(pick))
        if best is not None and pen >= best[0]:
            continue
        if all(m[pick[a], pick[b]] for (a, b), m in sep.items()):
            best = (pen, pick)
    if best is None:
        return None
    idx = dict.fromkeys(range(len(edges)), MID_INDEX)
    idx.update({j: opts[a][n][1] for a, (j, n) in enumerate(zip(free,
                                                              best[1]))})
    return [idx[j] for j in range(len(edges))], best[0]


def _options(edge, required, geom, fps, grid):
    opts = []
    bows = [BASE_BOW] if grid is None else set(grid.tolist()) | {BASE_BOW}
    for b in sorted(bows):
        c = candidate(edge, b, geom, fps)
        if (c.clear >= GAP_PT and c.inside) or (not required and is_base(b)):
            opts.append(c)
    return opts


def _cost_tensor(edges, fps, base, required, free, opts):
    k = len(free)
    fixed = [j for j in range(len(edges)) if j not in free]
    total = np.zeros([len(o) for o in opts])
    for a, i in enumerate(free):
        u = np.array([unary_cost(c, i in required)
                      + sum(pair_cost(c, edges[i], base[j], edges[j], fps)
                            for j in fixed) for c in opts[a]])
        shape = [1] * k
        shape[a] = len(u)
        total = total + u.reshape(shape)
    for (a, i), (b, j) in itertools.combinations(enumerate(free), 2):
        m = np.array([[pair_cost(ci, edges[i], cj, edges[j], fps)
                       for cj in opts[b]] for ci in opts[a]])
        shape = [1] * k
        shape[a], shape[b] = m.shape
        total = total + m.reshape(shape)
    return total


def _search(edges, geom, fps, base, required, free, keep_curve=()):
    """Best routing with the edges in ``free`` allowed to change; edges in
    ``keep_curve`` keep the v8 curve and may only move their arrowhead."""
    grid = BOW_GRID if len(free) <= 3 else BOW_GRID[::2]
    opts = [_options(edges[i], i in required, geom, fps,
                     None if i in keep_curve else grid) for i in free]
    if any(not o for o in opts):
        return None
    total = _cost_tensor(edges, fps, base, required, free, opts)
    best = None
    for f in np.argsort(total, axis=None)[:TOP_COMBOS]:
        if not np.isfinite(total.flat[f]):
            break
        pick = np.unravel_index(f, total.shape)
        chosen = {i: opts[a][n] for a, (i, n) in enumerate(zip(free, pick))}
        cands = [chosen.get(j, base[j]) for j in range(len(edges))]
        arrows = place_arrows(edges, cands, geom, fps, free)
        if arrows is None:
            continue
        cost = float(total.flat[f]) + arrows[1]
        if best is None or cost < best[0]:
            best = (cost, cands, arrows[0])
    return best


def _made_room(cand, arrow_idx):
    if not is_base(cand.bow):
        return "moved to make room"
    return "" if arrow_idx == MID_INDEX else "arrowhead moved to make room"


def route_cell(edges, geom):
    """Route list (one per edge, in input order) for one cell."""
    fps = footprints(geom)
    base = [candidate(e, BASE_BOW, geom, fps) for e in edges]
    heads = [head_shape(e, c, MID_INDEX, geom) for e, c in zip(edges, base)]
    why = [reason(e, c, fps, geom, heads[:i])
           for i, (e, c) in enumerate(zip(edges, base))]
    required = {i for i, r in enumerate(why) if r}
    if not required:
        return [Route(BASE_BOW, MID_INDEX, c.clear, "") for c in base]
    others = [i for i in range(len(edges)) if i not in required]
    # first try sliding arrowheads along unchanged curves wherever the
    # only problem is the arrowhead; bend those curves only if that fails
    # (an extra edge brought in to make room likewise first only slides
    # its arrowhead)
    heads_only = {i for i in required if arrow_only(why[i])}
    for slide_first in (True, False):
        for n_extra in range(3):
            sols = [s for ex in itertools.combinations(others, n_extra)
                    if (s := _search(edges, geom, fps, base, required,
                                     sorted(required) + list(ex),
                                     heads_only | set(ex) if slide_first
                                     else set()))]
            if sols:
                _, cands, arrows = min(sols, key=lambda s: s[0])
                return [Route(c.bow, a, c.clear, why[i] or _made_room(c, a))
                        for i, (c, a) in enumerate(zip(cands, arrows))]
    raise RuntimeError("no node-avoiding routing found for this cell")
