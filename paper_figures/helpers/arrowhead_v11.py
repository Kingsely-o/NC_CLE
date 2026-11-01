"""Exact footprint of a pathway arrowhead, in points.

The arrowhead is matplotlib marker ``(3, 0, ang - 90)`` of size ``ms`` with
the default 1 pt mitred outline in the same colour. Its visible shape is an
equilateral triangle with the apex at ``ang`` and circumradius
``ms / 2 + mew`` (the mitred stroke moves each side out by mew / 2, which
moves each vertex out by mew).
"""
from __future__ import annotations

import numpy as np

MEW_PT = 1.0


def triangle(centre, apex_deg, ms, mew=MEW_PT):
    """(3, 2) vertices of the visible arrowhead."""
    r = ms / 2 + mew
    ang = np.radians(apex_deg + np.array([0.0, 120.0, 240.0]))
    return np.asarray(centre, float) + r * np.column_stack([np.cos(ang),
                                                            np.sin(ang)])


def square(centre, half):
    """(4, 2) vertices of an axis-aligned square."""
    c = np.asarray(centre, float)
    return c + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)


def _cross(u, v):
    return u[0] * v[1] - u[1] * v[0]


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
    return float(np.hypot(*(p - (a + t * ab))))


def _segs_cross(a, b, c, d):
    d1, d2 = _cross(b - a, c - a), _cross(b - a, d - a)
    d3, d4 = _cross(d - c, a - c), _cross(d - c, b - c)
    return d1 * d2 <= 0 and d3 * d4 <= 0


def _edges(poly):
    return [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]


def inside(p, poly):
    s = [_cross(b - a, p - a) for a, b in _edges(poly)]
    return all(v >= 0 for v in s) or all(v <= 0 for v in s)


def point_dist(p, poly):
    """Distance from a point to a convex polygon (0 inside)."""
    p = np.asarray(p, float)
    if inside(p, poly):
        return 0.0
    return min(_seg_dist(p, a, b) for a, b in _edges(poly))


def poly_gap(P, Q):
    """Gap between two convex polygons (0 when they touch or overlap)."""
    if any(_segs_cross(a, b, c, d) for a, b in _edges(P) for c, d in _edges(Q)):
        return 0.0
    if inside(P[0], Q) or inside(Q[0], P):
        return 0.0
    return min(min(point_dist(v, Q) for v in P),
               min(point_dist(v, P) for v in Q))
