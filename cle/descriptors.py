"""The six morphological descriptors of a congested footprint.

All measurement is graph-native: it runs on the congested subgraph of the
road network, the set of congested segments at one frame together with
their incidences, and never on a rasterised image of the footprint.

    size     log(1 + total congested length in km)
    frag     log(1 + (Nc - 1)), Nc connected components under shared-node
             adjacency
    solidity convex-hull area of the congested-segment midpoints divided by
             the area of their principal-axis bounding box (hull fill
             fraction in [0, 1]); independent of the aspect ratio, so it is
             not redundant with elong
    elong    log(sqrt(lambda_large / lambda_small)) of the length-weighted
             midpoint covariance
    branchy  congested-subgraph nodes of degree >= 3 per km
    loops    log(1 + (E - N + C)), the cyclomatic number

Three auxiliary quantities are carried alongside but are never clustered
on: A (occupancy, congested length over the substrate's road length),
Rmax (share of congested length in the largest component) and severity.

The road graph is passed in as a dict of arrays, so this module is
independent of how the network was built:

    length_km      per-segment length
    start_node     per-segment start node id
    end_node       per-segment end node id
    node_to_links  node id -> the segments incident on it
"""

from __future__ import annotations

import math
from collections import Counter, deque

import numpy as np
from scipy.spatial import ConvexHull, QhullError

DESCRIPTORS = ["size", "frag", "solidity", "elong", "branchy", "loops"]
AUXILIARY = ["A", "Rmax", "severity"]
MIN_SEGMENTS = 4          # smaller footprints carry no well-defined shape


def connected_components(links: np.ndarray, graph: dict) -> list[np.ndarray]:
    """Components of the congested subgraph under shared-node adjacency."""
    links = np.asarray(links, dtype=np.int32)
    if len(links) == 0:
        return []
    link_set = {int(x) for x in links}
    seen: set[int] = set()
    components: list[np.ndarray] = []
    start_node, end_node = graph["start_node"], graph["end_node"]
    node_to_links = graph["node_to_links"]
    for first in links:
        origin = int(first)
        if origin in seen:
            continue
        queue = deque([origin])
        seen.add(origin)
        component = []
        while queue:
            current = queue.popleft()
            component.append(current)
            for node in (int(start_node[current]), int(end_node[current])):
                for neighbour in node_to_links.get(node, []):
                    neighbour = int(neighbour)
                    if neighbour in link_set and neighbour not in seen:
                        seen.add(neighbour)
                        queue.append(neighbour)
        components.append(np.asarray(component, dtype=np.int32))
    return components


def _cyclomatic(links: np.ndarray, graph: dict) -> tuple[int, int]:
    """Independent cycles of the congested subgraph, and its branch nodes."""
    start_node, end_node = graph["start_node"], graph["end_node"]
    degree: Counter = Counter()
    for link in links:
        degree[int(start_node[link])] += 1
        degree[int(end_node[link])] += 1
    branch_nodes = sum(1 for d in degree.values() if d >= 3)

    parent = {node: node for node in degree}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for link in links:
        a, b = find(int(start_node[link])), find(int(end_node[link]))
        if a != b:
            parent[a] = b
    n_components = len({find(node) for node in degree})
    cycles = max(len(links) - len(degree) + n_components, 0)
    return cycles, branch_nodes


def six_descriptors(links: np.ndarray, speed_ratios: dict,
                    substrate_length_km: float, graph: dict,
                    x: np.ndarray, y: np.ndarray) -> dict:
    """Descriptors of one frame's congested footprint.

    links               congested segment indices at this frame
    speed_ratios        segment index -> speed as a fraction of free flow,
                        used only for the auxiliary severity
    substrate_length_km road length of the event's substrate, the
                        denominator of the occupancy A
    x, y                projected midpoint coordinates, one per segment
    """
    links = np.asarray(links, dtype=np.int32)
    length = np.asarray(graph["length_km"], dtype=float)
    if len(links) < MIN_SEGMENTS:
        return {f: 0.0 for f in DESCRIPTORS + AUXILIARY}

    total_length = float(length[links].sum())
    components = connected_components(links, graph)
    component_length = np.array([float(length[c].sum()) for c in components])
    r_max = float(component_length.max() / max(total_length, 1e-9))

    # elongation: principal axes of the length-weighted midpoint covariance
    xs, ys = x[links], y[links]
    weights = np.maximum(length[links], 1e-6)
    covariance = np.cov(np.vstack([xs, ys]), aweights=weights)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    lam_low, lam_high = float(eigenvalues[0]), float(eigenvalues[1])
    elongation = (math.log(max(math.sqrt(lam_high / lam_low), 1.0))
                  if lam_low > 1e-12 else 0.0)

    # solidity: hull fill fraction in the principal frame, aspect-invariant
    points = np.column_stack([xs, ys])
    solidity = 0.0
    if len(points) >= 3:
        try:
            hull_area = float(ConvexHull(points).volume)   # 2D volume = area
            projected = points @ eigenvectors
            box_area = float(np.ptp(projected[:, 0]) * np.ptp(projected[:, 1]))
            solidity = (float(np.clip(hull_area / box_area, 0.0, 1.0))
                        if box_area > 1e-12 else 0.0)
        except (QhullError, ValueError):
            solidity = 0.0

    cycles, branch_nodes = _cyclomatic(links, graph)

    ratios = np.array([speed_ratios.get(int(link), np.nan) for link in links])
    valid = np.isfinite(ratios)
    severity = (float(np.average(np.clip(1 - ratios[valid], 0, 1),
                                 weights=weights[valid]))
                if valid.any() else 1.0)

    return {
        "size": math.log1p(total_length),
        "frag": math.log1p(max(len(components) - 1, 0)),
        "solidity": float(solidity),
        "elong": float(elongation),
        "branchy": float(branch_nodes / max(total_length, 1e-9)),
        "loops": math.log1p(cycles),
        "A": float(total_length / max(substrate_length_km, 1e-9)),
        "Rmax": r_max,
        "severity": severity,
    }
