"""Detect Congestion Lifecycle Events as space-time connected components.

frames -> spatial clustering (links sharing a road-network node) + temporal
linking (same link congested within `gap` snapshots) via one union-find over
(link, t) cells. Each component = a CLE; attributes describe its lifecycle.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import congestion as cong
from .io_min import load_json, parse_ts


def congested_frames(snapshot_paths, graph: dict, v_ff: np.ndarray, q: float):
    """Return (frames, ts_list): per-snapshot {link_idx: rel_speed<q} + timestamps."""
    link_index = graph["link_index"]
    frames, ts_list = [], []
    for path in snapshot_paths:
        payload = load_json(path)
        if payload is None:
            continue
        ts = parse_ts(path, payload)
        if ts is None:
            continue
        speeds = cong.snapshot_speeds(payload, link_index)
        rmap = {}
        for idx, v in speeds.items():
            ff = v_ff[idx]
            if np.isfinite(ff) and ff > 1e-6:
                r = v / ff
                if r < q:
                    rmap[idx] = r
        frames.append(rmap)
        ts_list.append(ts.isoformat())
    return frames, ts_list


class _UF:
    def __init__(self):
        self.p = []

    def add(self) -> int:
        self.p.append(len(self.p))
        return len(self.p) - 1

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def spacetime_components(frames, graph: dict, gap: int = 2):
    """Union-find over (link,t) cells. Returns dict root -> list[(t, link)]."""
    sn, en = graph["start_node"], graph["end_node"]
    uf = _UF()
    cell: dict[tuple, int] = {}
    last_seen: dict[int, int] = {}
    for t, rmap in enumerate(frames):
        links = list(rmap.keys())
        for l in links:
            cell[(t, l)] = uf.add()
        # spatial: links sharing a road-network node, within this snapshot
        node_cl: dict[int, list[int]] = defaultdict(list)
        for l in links:
            node_cl[int(sn[l])].append(l)
            node_cl[int(en[l])].append(l)
        for ls in node_cl.values():
            if len(ls) > 1:
                c0 = cell[(t, ls[0])]
                for l in ls[1:]:
                    uf.union(c0, cell[(t, l)])
        # temporal: same link congested within `gap` snapshots
        for l in links:
            pt = last_seen.get(l)
            if pt is not None and (t - pt) <= gap + 1:
                uf.union(cell[(t, l)], cell[(pt, l)])
            last_seen[l] = t
    comps: dict[int, list[tuple]] = defaultdict(list)
    for (t, l), cid in cell.items():
        comps[uf.find(cid)].append((t, l))
    return comps


def cle_attributes(cells, frames, graph: dict, ts_list) -> dict:
    """Lifecycle attributes for one CLE (list of (t, link))."""
    length_km = graph["length_km"]
    sn, en = graph["start_node"], graph["end_node"]
    by_t: dict[int, list[int]] = defaultdict(list)
    for t, l in cells:
        by_t[t].append(l)
    ts = sorted(by_t)
    all_links = {l for _, l in cells}

    extent_km, mean_r, centroids = [], [], []
    total_delay = 0.0
    for t in ts:
        links = by_t[t]
        ekm = float(sum(length_km[l] for l in links))
        rr = [frames[t][l] for l in links]
        extent_km.append(ekm)
        mean_r.append(float(np.mean(rr)))
        total_delay += float(sum(length_km[l] * (1.0 - frames[t][l]) for l in links))
        # centroid via node ids is meaningless; skip precise centroid in PoC
        centroids.append((t, len(links), ekm))

    peak_i = int(np.argmax(extent_km))
    duration_min = (ts[-1] - ts[0] + 1) * 5
    peak_links = by_t[ts[peak_i]]

    # --- birth / first-15-min features (available AT BIRTH, for predictability test) ---
    e3 = min(3, len(ts) - 1)  # ~15 min after onset (3 snapshots)
    onset_extent_km = round(extent_km[0], 4)
    onset_severity_r = round(mean_r[0], 3)
    onset_n_links = len(by_t[ts[0]])
    size_15min_km = round(extent_km[e3], 4)
    early_growth_km_per_min = round((extent_km[e3] - extent_km[0]) / max(e3 * 5, 5), 5)
    c_lat = float(np.mean([graph["mid_lat"][l] for l in peak_links]))
    c_lon = float(np.mean([graph["mid_lon"][l] for l in peak_links]))

    # --- road-network structure features (for lifecycle-class comparison, Fig D) ---
    import math
    cats = graph["road_cat"]; mlat = graph["mid_lat"]; mlon = graph["mid_lon"]
    n2l = graph.get("node_to_links")
    exp_frac = float(np.mean([1.0 if cats[l] == "1" else 0.0 for l in all_links]))
    art_frac = float(np.mean([1.0 if cats[l] in ("1", "2", "3") else 0.0 for l in all_links]))
    plat = [mlat[l] for l in peak_links]; plon = [mlon[l] for l in peak_links]
    lat0 = float(np.mean(plat))
    dlat_km = (max(plat) - min(plat)) * 111.32
    dlon_km = (max(plon) - min(plon)) * 111.32 * math.cos(math.radians(lat0))
    diag = max((dlat_km ** 2 + dlon_km ** 2) ** 0.5, 0.05)
    elong = max(dlat_km, dlon_km) / max(min(dlat_km, dlon_km), 0.05)  # bbox aspect: linear>>1
    path_ratio = max(extent_km) / diag  # ~1 corridor laid end-to-end, >>1 dense blob
    if n2l is not None:
        degs = []
        for l in all_links:
            degs.append(len(n2l.get(int(sn[l]), [])))
            degs.append(len(n2l.get(int(en[l]), [])))
        mean_degree = round(float(np.mean(degs)), 2) if degs else None
    else:
        mean_degree = None
    return {
        "exp_frac": round(exp_frac, 3),
        "arterial_frac": round(art_frac, 3),
        "elongation": round(elong, 2),
        "path_ratio": round(path_ratio, 2),
        "mean_degree": mean_degree,
        "onset_extent_km": onset_extent_km,
        "onset_severity_r": onset_severity_r,
        "onset_n_links": onset_n_links,
        "size_15min_km": size_15min_km,
        "early_growth_km_per_min": early_growth_km_per_min,
        "centroid_lat": round(c_lat, 5),
        "centroid_lon": round(c_lon, 5),
        "onset": ts_list[ts[0]],
        "end": ts_list[ts[-1]],
        "duration_min": duration_min,
        "n_snapshots": len(ts),
        "n_links_total": len(all_links),
        "peak_extent_km": round(max(extent_km), 3),
        "peak_n_links": max(len(by_t[t]) for t in ts),
        "time_to_peak_min": (ts[peak_i] - ts[0]) * 5,
        "peak_severity_min_r": round(min(mean_r), 3),
        "total_delay_km_units": round(total_delay, 2),
        "growth_km_per_min": round((extent_km[peak_i] - extent_km[0]) / max((ts[peak_i] - ts[0]) * 5, 5), 4),
    }


def build_cles(frames, graph, ts_list, gap=2, min_dur_snaps=3, min_links=3):
    comps = spacetime_components(frames, graph, gap=gap)
    cles = []
    for root, cells in comps.items():
        tset = {t for t, _ in cells}
        lset = {l for _, l in cells}
        if len(tset) < min_dur_snaps or len(lset) < min_links:
            continue
        cles.append(cle_attributes(cells, frames, graph, ts_list))
    cles.sort(key=lambda c: c["total_delay_km_units"], reverse=True)
    return cles, len(comps)
