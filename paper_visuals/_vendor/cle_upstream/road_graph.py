"""Build the directed road-link network from one speed_bands snapshot.

LTA speed links are directed segments with Start/End coordinates. We map each
endpoint to an integer node (coords rounded to ~1 m) and record, per link, its
start/end node, length, and category. Connected components of CONGESTED links
at detection time are found by union-find over links sharing a network node, so
we persist node->links rather than a full link-adjacency matrix.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np

from .io_min import values


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def build(payload, round_dp: int = 5) -> dict:
    """Return graph dict: link_ids, start_node, end_node, length_km, road_cat,
    node_to_links, link_index (LinkID->idx)."""
    node_of: dict[tuple, int] = {}

    def node_id(lat: float, lon: float) -> int:
        key = (round(lat, round_dp), round(lon, round_dp))
        if key not in node_of:
            node_of[key] = len(node_of)
        return node_of[key]

    link_ids, start_node, end_node, length_km, road_cat = [], [], [], [], []
    mid_lat, mid_lon, segments = [], [], []
    for rec in values(payload):
        try:
            slat, slon = float(rec["StartLat"]), float(rec["StartLon"])
            elat, elon = float(rec["EndLat"]), float(rec["EndLon"])
            lid = str(rec["LinkID"])
        except (KeyError, ValueError, TypeError):
            continue
        link_ids.append(lid)
        sn, en = node_id(slat, slon), node_id(elat, elon)
        start_node.append(sn)
        end_node.append(en)
        length_km.append(_haversine_km(slat, slon, elat, elon))
        road_cat.append(str(rec.get("RoadCategory", "")))
        mid_lat.append((slat + elat) / 2.0)
        mid_lon.append((slon + elon) / 2.0)
        segments.append([[slon, slat], [elon, elat]])  # (x=lon, y=lat) for LineCollection

    start_node = np.array(start_node, dtype=np.int32)
    end_node = np.array(end_node, dtype=np.int32)
    node_to_links: dict[int, list[int]] = {}
    for idx in range(len(link_ids)):
        node_to_links.setdefault(int(start_node[idx]), []).append(idx)
        node_to_links.setdefault(int(end_node[idx]), []).append(idx)

    return {
        "link_ids": link_ids,
        "link_index": {lid: i for i, lid in enumerate(link_ids)},
        "start_node": start_node,
        "end_node": end_node,
        "length_km": np.array(length_km, dtype=np.float32),
        "road_cat": road_cat,
        "mid_lat": np.array(mid_lat, dtype=np.float64),
        "mid_lon": np.array(mid_lon, dtype=np.float64),
        "segments": np.array(segments, dtype=np.float64),  # (n_links, 2, 2): [[lon0,lat0],[lon1,lat1]]
        "node_to_links": node_to_links,
        "n_nodes": len(node_of),
    }


def save(graph: dict, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(graph, f, protocol=4)


def load(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def stats(graph: dict) -> dict:
    deg: dict[int, int] = {n: len(ls) for n, ls in graph["node_to_links"].items()}
    degs = np.array(list(deg.values()))
    # a link is "isolated" if both its nodes are touched only by itself
    n2l = graph["node_to_links"]
    isolated = 0
    for i in range(len(graph["link_ids"])):
        s, e = int(graph["start_node"][i]), int(graph["end_node"][i])
        if len(n2l.get(s, [])) <= 1 and len(n2l.get(e, [])) <= 1:
            isolated += 1
    return {
        "n_links": len(graph["link_ids"]),
        "n_nodes": graph["n_nodes"],
        "node_degree_mean": float(degs.mean()),
        "node_degree_p95": float(np.percentile(degs, 95)),
        "node_degree_max": int(degs.max()),
        "isolated_links": int(isolated),
        "isolated_frac": round(isolated / max(len(graph["link_ids"]), 1), 4),
        "length_km_median": float(np.median(graph["length_km"])),
    }
