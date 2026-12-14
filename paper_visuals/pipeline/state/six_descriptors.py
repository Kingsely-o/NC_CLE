"""Six-descriptor calculation used by the Supplementary Fig. 2 state gallery.

The same descriptors as cle/descriptors.py (Main Table 1), computed from the
reconstructed congested links of one frame. State fitting is not part of this
helper.
"""
from __future__ import annotations

import math
import pathlib
import sys
from collections import Counter

import numpy as np
from scipy.spatial import ConvexHull, QhullError

PROJECT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "pipeline/state"))
import run_state_pipeline as rsp

DESC = ["size", "frag", "solidity", "elong", "branchy", "loops"]
AUX = ["A", "Rmax", "severity"]


def six_descriptors(links: np.ndarray, rmap: dict, substrate_len: float, graph: dict,
                    x: np.ndarray, y: np.ndarray) -> dict:
    links = np.asarray(links, dtype=np.int32)
    length = np.asarray(graph["length_km"], dtype=float)
    if len(links) < 4:
        return {f: 0.0 for f in DESC + AUX}
    L = float(length[links].sum())
    comps = rsp.connected_components(links, graph)
    comp_len = np.array([float(length[c].sum()) for c in comps])
    largest = comps[int(np.argmax(comp_len))]
    rmax = float(comp_len.max() / max(L, 1e-9))

    # elongation from length-weighted midpoint covariance principal axes
    xx, yy = x[links], y[links]
    w = np.maximum(length[links], 1e-6)
    cov = np.cov(np.vstack([xx, yy]), aweights=w)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 0.0, None)
    lam_lo, lam_hi = float(evals[0]), float(evals[1])
    elong = math.log(max(math.sqrt(lam_hi / lam_lo), 1.0)) if lam_lo > 1e-12 else 0.0

    # solidity = hull fill fraction, independent of aspect ratio:
    # convex-hull area of midpoints / principal-axis bounding-box area
    pts = np.column_stack([xx, yy])
    solidity = 0.0
    if len(pts) >= 3:
        try:
            hull_area = float(ConvexHull(pts).volume)   # 2D "volume" = area
            proj = pts @ evecs                          # rotate to principal frame
            bbox_area = float(np.ptp(proj[:, 0]) * np.ptp(proj[:, 1]))
            solidity = float(np.clip(hull_area / bbox_area, 0.0, 1.0)) if bbox_area > 1e-12 else 0.0
        except (QhullError, ValueError):
            solidity = 0.0

    # branchy: degree>=3 nodes of the congested subgraph per length
    sn, en = graph["start_node"], graph["end_node"]
    deg = Counter()
    for lk in links:
        deg[int(sn[lk])] += 1
        deg[int(en[lk])] += 1
    branch_nodes = sum(1 for d in deg.values() if d >= 3)

    # loops: cyclomatic number E - N + C on the congested subgraph
    nodes = set(deg)
    parent = {n: n for n in nodes}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for lk in links:
        a, b = find(int(sn[lk])), find(int(en[lk]))
        if a != b:
            parent[a] = b
    n_comp = len({find(n) for n in nodes})
    cyclomatic = max(len(links) - len(nodes) + n_comp, 0)

    ratios = np.array([rmap.get(int(lk), np.nan) for lk in links])
    valid = np.isfinite(ratios)
    severity = float(np.average(np.clip(1 - ratios[valid], 0, 1),
                                weights=w[valid])) if valid.any() else 1.0
    return {
        "size": math.log1p(L),
        "frag": math.log1p(max(len(comps) - 1, 0)),
        "solidity": float(solidity),
        "elong": float(elong),
        "branchy": float(branch_nodes / max(L, 1e-9)),
        "loops": math.log1p(cyclomatic),
        "A": float(L / max(substrate_len, 1e-9)),
        "Rmax": rmax,
        "severity": severity,
    }
