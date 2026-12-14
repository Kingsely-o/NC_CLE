"""Event-specific congestion morphology state pipeline for Singapore.

This script deliberately avoids the old loop/orientation_nnd storyline.  It
rebuilds congestion lifecycle episodes with their per-frame link sets, defines
an event-specific fixed road substrate, learns data-driven morphology states,
and tests how road-substrate signatures modulate state transitions.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import pathlib
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import KFold, cross_val_score

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
ROOT = pathlib.Path(os.environ.get("LTA_CLE_ROOT", PROJECT_ROOT / "external_data"))
HERE = PROJECT_ROOT
FULL_OUT = ROOT / "ideas/morph_loop/out/full_period_2026-04-20_2026-06-30"
CACHE = ROOT / "ideas/morph_loop/cache"
DEFAULT_RAW_FALLBACK = pathlib.Path(os.environ.get("LTA_TRAFFIC_SPEED_BANDS", ROOT / "raw/traffic_speed_bands"))

sys.path.insert(0, str(PROJECT_ROOT / "_vendor"))
from cle_upstream import road_graph  # noqa: E402
from cle_upstream.detect import congested_frames, spacetime_components  # noqa: E402


KM_LAT = 111.32
MIN_LINKS_LIFE = 14
MIN_SNAPS = 6
MIN_T_LINKS = 4
FRAME_MINUTES = 5.0
STATE_FEATURES = [
    "A",
    "Nc",
    "Cmax",
    "Rmax",
    "Hc",
    "F",
    "Dmax",
    "B",
    "Eshape",
    "Cshape",
    "alpha_c",
    "severity",
]
SUBSTRATE_FEATURES = [
    "rho_L",
    "rho_N",
    "p1",
    "p3",
    "p4",
    "alpha",
    "H_theta",
    "O",
    "E_long",
    "R_radial",
    "C_b",
    "tau_tree",
    "kappa",
]
TYPE_ORDER = ["grid_like", "linear_corridor", "radial", "tributary", "organic", "mixed_chaotic"]
# SUBSTRATE_SCHEME=four collapses the taxonomy to Grid/Linear/Organic/Mixed:
# radial and tributary templates are dropped, mixed stays the ambiguity class.
SUBSTRATE_SCHEME = os.environ.get("SUBSTRATE_SCHEME", "six")
if SUBSTRATE_SCHEME == "four":
    TYPE_ORDER = ["grid_like", "linear_corridor", "organic", "mixed_chaotic"]
TYPE_COLORS = {
    "grid_like": "#15803d",
    "linear_corridor": "#ea580c",
    "radial": "#7c3aed",
    "tributary": "#2563eb",
    "organic": "#8b5a2b",
    "mixed_chaotic": "#6b7280",
}
PHASE_ORDER = ["onset", "growth", "peak_plateau", "recovery", "residual"]


@dataclass
class DayComponents:
    day: str
    frames: list[dict[int, float]]
    ts: list[str]
    components: list[list[tuple[int, int]]]
    frame_source: str


@dataclass
class Episode:
    event_id: str
    day: str
    cells: list[tuple[int, int]]
    by_t: dict[int, list[int]]
    ratios_by_t: dict[int, dict[int, float]]
    t_sorted: list[int]
    footprint_links: np.ndarray
    start_t: int
    end_t: int
    peak_t: int
    start_ts: str
    end_ts: str
    peak_ts: str
    n_snaps: int
    n_links_life: int
    peak_cov_km: float
    duration_min: float
    centroid_x: float
    centroid_y: float
    day_n_frames: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", default="all")
    parser.add_argument("--q", type=float, default=0.5)
    parser.add_argument("--gap", type=int, default=2)
    parser.add_argument("--buffer-km", type=float, default=0.5)
    parser.add_argument("--sensitivity-buffers", default="0.3,0.8")
    parser.add_argument("--k-min", type=int, default=3)
    parser.add_argument("--k-max", type=int, default=12)
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "outputs/singapore_mook_raw72")
    parser.add_argument("--max-days", type=int, default=0)
    parser.add_argument("--max-events", type=int, default=0)
    parser.add_argument("--frames-source", choices=["auto", "raw", "cache"], default="auto")
    parser.add_argument("--raw-root", type=pathlib.Path, default=None)
    parser.add_argument("--min-links", type=int, default=MIN_LINKS_LIFE)
    parser.add_argument("--min-snaps", type=int, default=MIN_SNAPS)
    parser.add_argument("--min-t-links", type=int, default=MIN_T_LINKS)
    parser.add_argument("--merge-time-gap", type=int, default=2)
    parser.add_argument("--merge-jaccard", type=float, default=0.20)
    parser.add_argument("--merge-centroid-km", type=float, default=1.0)
    parser.add_argument("--fit-max-active", type=int, default=220_000)
    parser.add_argument("--fit-max-zero", type=int, default=60_000)
    parser.add_argument("--plot-max-segments", type=int, default=4000)
    return parser.parse_args()


def read_manifest() -> dict:
    if not (FULL_OUT / "manifest.json").exists():
        return {}
    return json.loads((FULL_OUT / "manifest.json").read_text(encoding="utf-8"))


def processed_days(manifest: dict, days_arg: str, max_days: int) -> list[str]:
    if days_arg == "all":
        days = list(manifest.get("processed_days") or manifest.get("raw_days") or [])
        if not days:
            days = sorted(p.stem.replace("cong_", "") for p in CACHE.glob("cong_2026-*.npz"))
    else:
        days = [d.strip() for d in days_arg.split(",") if d.strip()]
    if max_days > 0:
        days = days[:max_days]
    return days


def choose_raw_root(manifest: dict, requested: pathlib.Path | None) -> pathlib.Path | None:
    candidates = []
    if requested is not None:
        candidates.append(requested)
    raw_manifest = manifest.get("raw_root")
    if raw_manifest:
        candidates.append(pathlib.Path(raw_manifest))
    candidates.append(DEFAULT_RAW_FALLBACK)
    for path in candidates:
        if path.exists() and path.is_dir():
            return path
    return None


def load_graph_vff() -> tuple[dict, np.ndarray]:
    graph = road_graph.load(ROOT / "artifacts/base_full/graph.pkl")
    v_ff = np.load(ROOT / "artifacts/base_full/v_ff.npz")["v_ff"]
    return graph, v_ff


def projected_xy(graph: dict) -> tuple[np.ndarray, np.ndarray, float, float]:
    lon = np.asarray(graph["mid_lon"], dtype=float)
    lat = np.asarray(graph["mid_lat"], dtype=float)
    lon0 = float(np.nanmin(lon))
    lat0 = float(np.nanmin(lat))
    lat_ref = float(np.nanmean(lat))
    x = (lon - lon0) * KM_LAT * math.cos(math.radians(lat_ref))
    y = (lat - lat0) * KM_LAT
    return x, y, lon0, lat0


def build_link_neighbors(graph: dict) -> list[np.ndarray]:
    n_links = len(graph["link_ids"])
    out: list[set[int]] = [set() for _ in range(n_links)]
    for links in graph["node_to_links"].values():
        local = [int(x) for x in links]
        if len(local) < 2:
            continue
        for link in local:
            out[link].update(x for x in local if x != link)
    return [np.asarray(sorted(v), dtype=np.int32) for v in out]


def load_cached_day(day: str) -> tuple[list[dict[int, float]], list[str]]:
    path = CACHE / f"cong_{day}.npz"
    z = np.load(path, allow_pickle=True)
    off = z["off"]
    idx = z["idx"].astype(np.int32, copy=False)
    ts = [str(x) for x in z["ts"]]
    n = min(len(ts), len(off) - 1)
    frames = [{int(link): 0.0 for link in idx[off[i] : off[i + 1]]} for i in range(n)]
    return frames, ts[:n]


def raw_paths_for_day(raw_root: pathlib.Path | None, day: str) -> list[pathlib.Path]:
    if raw_root is None:
        return []
    folder = raw_root / day
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.glob("*.json") if not p.name.startswith("_"))


def load_day_components(
    day: str,
    graph: dict,
    v_ff: np.ndarray,
    raw_root: pathlib.Path | None,
    frames_source: str,
    q: float,
    gap: int,
) -> DayComponents | None:
    source = frames_source
    paths = raw_paths_for_day(raw_root, day)
    if frames_source == "auto":
        source = "raw" if paths else "cache"
    if source == "raw":
        if not paths:
            source = "cache"
        else:
            frames, ts = congested_frames(paths, graph, v_ff, q)
    if source == "cache":
        cache_path = CACHE / f"cong_{day}.npz"
        if not cache_path.exists():
            return None
        frames, ts = load_cached_day(day)
    if not frames:
        return None
    comps = spacetime_components(frames, graph, gap=gap)
    return DayComponents(day=day, frames=frames, ts=ts, components=list(comps.values()), frame_source=source)


def connected_components(links: np.ndarray, graph: dict) -> list[np.ndarray]:
    links = np.asarray(links, dtype=np.int32)
    if len(links) == 0:
        return []
    link_set = set(int(x) for x in links)
    seen: set[int] = set()
    comps: list[np.ndarray] = []
    sn = graph["start_node"]
    en = graph["end_node"]
    node_to_links = graph["node_to_links"]
    for link0 in links:
        start = int(link0)
        if start in seen:
            continue
        q = deque([start])
        seen.add(start)
        comp = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            for node in (int(sn[cur]), int(en[cur])):
                for nb in node_to_links.get(node, []):
                    nb = int(nb)
                    if nb in link_set and nb not in seen:
                        seen.add(nb)
                        q.append(nb)
        comps.append(np.asarray(comp, dtype=np.int32))
    return comps


def normalized_entropy(values: np.ndarray) -> float:
    vals = np.asarray(values, dtype=float)
    vals = vals[vals > 0]
    if vals.size < 2:
        return 0.0
    p = vals / vals.sum()
    return float(-(p * np.log(p)).sum() / np.log(len(vals)))


def meshedness(links: np.ndarray, graph: dict) -> float:
    links = np.asarray(links, dtype=np.int32)
    if len(links) == 0:
        return 0.0
    sn = graph["start_node"]
    en = graph["end_node"]
    node_map: dict[int, int] = {}
    for link in links:
        node_map.setdefault(int(sn[link]), len(node_map))
        node_map.setdefault(int(en[link]), len(node_map))
    n_nodes = len(node_map)
    if n_nodes < 3:
        return 0.0
    parent = list(range(n_nodes))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for link in links:
        a = find(node_map[int(sn[link])])
        b = find(node_map[int(en[link])])
        if a != b:
            parent[b] = a
    n_comp = len({find(i) for i in range(n_nodes)})
    return float(max((len(links) - n_nodes + n_comp) / max(2 * n_nodes - 5, 1), 0.0))


def elongation_and_isotropy(links: np.ndarray, graph: dict, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    links = np.asarray(links, dtype=np.int32)
    if len(links) < 3:
        return 0.0, 0.0
    xx = x[links]
    yy = y[links]
    w = np.asarray(graph["length_km"][links], dtype=float)
    try:
        cov = np.cov(np.vstack([xx - np.average(xx, weights=np.maximum(w, 1e-6)), yy - np.average(yy, weights=np.maximum(w, 1e-6))]), aweights=np.maximum(w, 1e-6))
    except Exception:
        return 0.0, 0.0
    eig = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    isotropy = float(eig[0] / eig[1]) if eig[1] > 1e-9 else 0.0
    elong = float(np.clip(1.0 - isotropy, 0.0, 1.0))
    return elong, isotropy


def component_diameter(links: np.ndarray, x: np.ndarray, y: np.ndarray, max_points: int = 260) -> float:
    links = np.asarray(links, dtype=np.int32)
    if len(links) < 2:
        return 0.0
    if len(links) > max_points:
        rng = np.random.default_rng(len(links))
        links = np.sort(rng.choice(links, size=max_points, replace=False))
    pts = np.column_stack([x[links], y[links]])
    diff = pts[:, None, :] - pts[None, :, :]
    return float(np.sqrt(np.max(np.sum(diff * diff, axis=2))))


def terminal_link_ratio(links: np.ndarray, graph: dict) -> float:
    links = np.asarray(links, dtype=np.int32)
    if len(links) == 0:
        return 0.0
    sn = graph["start_node"]
    en = graph["end_node"]
    deg = Counter()
    for link in links:
        deg[int(sn[link])] += 1
        deg[int(en[link])] += 1
    terminal = 0
    for link in links:
        if deg[int(sn[link])] == 1 or deg[int(en[link])] == 1:
            terminal += 1
    return float(terminal / max(len(links), 1))


def substrate_for_footprint(
    footprint: np.ndarray,
    buffer_km: float,
    tree: cKDTree,
    reliable_idx: np.ndarray,
    neighbors: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    footprint = np.asarray(footprint, dtype=np.int32)
    if len(footprint) == 0:
        return footprint
    query_pts = np.column_stack([x[footprint], y[footprint]])
    positions: set[int] = set()
    for local in tree.query_ball_point(query_pts, r=buffer_km):
        positions.update(int(pos) for pos in local)
    links = set(int(reliable_idx[pos]) for pos in positions)
    for link in list(links):
        links.update(int(nb) for nb in neighbors[link])
    return np.asarray(sorted(links), dtype=np.int32)


def component_candidate(
    cells: list[tuple[int, int]],
    day_data: DayComponents,
    graph: dict,
    x: np.ndarray,
    y: np.ndarray,
    length: np.ndarray,
    tree: cKDTree,
    reliable_idx: np.ndarray,
    neighbors: list[np.ndarray],
    min_links: int,
    min_snaps: int,
) -> dict | None:
    tset = {int(t) for t, _ in cells}
    lset = {int(link) for _, link in cells}
    if len(tset) < min_snaps or len(lset) < min_links:
        return None
    by_t: dict[int, list[int]] = defaultdict(list)
    for t, link in cells:
        by_t[int(t)].append(int(link))
    cov = {t: float(length[np.asarray(links, dtype=np.int32)].sum()) for t, links in by_t.items()}
    if not cov:
        return None
    footprint = np.asarray(sorted(lset), dtype=np.int32)
    w = np.maximum(length[footprint], 1e-6)
    centroid_x = float(np.average(x[footprint], weights=w))
    centroid_y = float(np.average(y[footprint], weights=w))
    catch = substrate_for_footprint(footprint, 0.5, tree, reliable_idx, neighbors, x, y)
    return {
        "cells": list(cells),
        "by_t": by_t,
        "tmin": min(tset),
        "tmax": max(tset),
        "peak_t": int(max(cov, key=cov.get)),
        "footprint": footprint,
        "catchment": catch,
        "centroid_x": centroid_x,
        "centroid_y": centroid_y,
        "peak_cov": float(max(cov.values())),
    }


class UF:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return 0.0
    sa = set(int(x) for x in a)
    sb = set(int(x) for x in b)
    return len(sa & sb) / max(len(sa | sb), 1)


def merge_candidates(cands: list[dict], time_gap: int, jaccard_min: float, centroid_km: float) -> list[list[dict]]:
    if not cands:
        return []
    order = sorted(range(len(cands)), key=lambda i: (cands[i]["tmin"], cands[i]["tmax"]))
    uf = UF(len(cands))
    for ii, i in enumerate(order):
        a = cands[i]
        for j in order[ii + 1 :]:
            b = cands[j]
            if b["tmin"] > a["tmax"] + time_gap:
                break
            if a["tmin"] > b["tmax"] + time_gap:
                continue
            dx = a["centroid_x"] - b["centroid_x"]
            dy = a["centroid_y"] - b["centroid_y"]
            dist = math.hypot(dx, dy)
            if dist <= centroid_km or jaccard(a["catchment"], b["catchment"]) >= jaccard_min:
                uf.union(i, j)
    groups: dict[int, list[dict]] = defaultdict(list)
    for idx, cand in enumerate(cands):
        groups[uf.find(idx)].append(cand)
    return list(groups.values())


def make_episode(
    group: list[dict],
    event_id: str,
    day_data: DayComponents,
    graph: dict,
    x: np.ndarray,
    y: np.ndarray,
    length: np.ndarray,
) -> Episode:
    cells = []
    by_t: dict[int, list[int]] = defaultdict(list)
    for cand in group:
        cells.extend(cand["cells"])
        for t, links in cand["by_t"].items():
            by_t[int(t)].extend(int(link) for link in links)
    by_t = {t: sorted(set(links)) for t, links in by_t.items()}
    ratios_by_t = {
        t: {int(link): float(day_data.frames[t].get(int(link), np.nan)) for link in links}
        for t, links in by_t.items()
        if 0 <= t < len(day_data.frames)
    }
    t_sorted = sorted(by_t)
    footprint = np.asarray(sorted({link for links in by_t.values() for link in links}), dtype=np.int32)
    cov = {t: float(length[np.asarray(by_t[t], dtype=np.int32)].sum()) for t in t_sorted}
    peak_t = int(max(cov, key=cov.get))
    w = np.maximum(length[footprint], 1e-6)
    centroid_x = float(np.average(x[footprint], weights=w))
    centroid_y = float(np.average(y[footprint], weights=w))
    return Episode(
        event_id=event_id,
        day=day_data.day,
        cells=[],
        by_t=by_t,
        ratios_by_t=ratios_by_t,
        t_sorted=t_sorted,
        footprint_links=footprint,
        start_t=int(t_sorted[0]),
        end_t=int(t_sorted[-1]),
        peak_t=peak_t,
        start_ts=day_data.ts[t_sorted[0]],
        end_ts=day_data.ts[t_sorted[-1]],
        peak_ts=day_data.ts[peak_t],
        n_snaps=len(t_sorted),
        n_links_life=int(len(footprint)),
        peak_cov_km=float(cov[peak_t]),
        duration_min=float((t_sorted[-1] - t_sorted[0]) * FRAME_MINUTES),
        centroid_x=centroid_x,
        centroid_y=centroid_y,
        day_n_frames=len(day_data.frames),
    )


def reconstruct_episodes(
    days: list[str],
    graph: dict,
    v_ff: np.ndarray,
    raw_root: pathlib.Path | None,
    args: argparse.Namespace,
    tree: cKDTree,
    reliable_idx: np.ndarray,
    neighbors: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[list[Episode], dict[str, DayComponents], dict]:
    length = np.asarray(graph["length_km"], dtype=float)
    episodes: list[Episode] = []
    day_store: dict[str, DayComponents] = {}
    stats = {
        "days_requested": len(days),
        "days_loaded": 0,
        "components_raw": 0,
        "components_filtered": 0,
        "episodes_after_merge": 0,
        "frame_sources": Counter(),
    }
    for day in days:
        day_data = load_day_components(day, graph, v_ff, raw_root, args.frames_source, args.q, args.gap)
        if day_data is None:
            print(f"{day}: no frames available", flush=True)
            continue
        day_store[day] = DayComponents(
            day=day,
            frames=[],
            ts=day_data.ts,
            components=[],
            frame_source=day_data.frame_source,
        )
        stats["days_loaded"] += 1
        stats["frame_sources"][day_data.frame_source] += 1
        stats["components_raw"] += len(day_data.components)
        cands = []
        for comp in day_data.components:
            cand = component_candidate(
                comp,
                day_data,
                graph,
                x,
                y,
                length,
                tree,
                reliable_idx,
                neighbors,
                args.min_links,
                args.min_snaps,
            )
            if cand is not None:
                cands.append(cand)
        stats["components_filtered"] += len(cands)
        groups = merge_candidates(cands, args.merge_time_gap, args.merge_jaccard, args.merge_centroid_km)
        for group in groups:
            event_id = f"{day}_{len(episodes) + 1:05d}"
            episodes.append(make_episode(group, event_id, day_data, graph, x, y, length))
            if args.max_events and len(episodes) >= args.max_events:
                break
        print(f"{day}: frames={len(day_data.frames)} source={day_data.frame_source} comps={len(day_data.components)} filtered={len(cands)} episodes={len(groups)} total={len(episodes)}", flush=True)
        if args.max_events and len(episodes) >= args.max_events:
            break
    stats["episodes_after_merge"] = len(episodes)
    stats["frame_sources"] = dict(stats["frame_sources"])
    return episodes, day_store, stats


def node_degree_stats(links: np.ndarray, graph: dict) -> tuple[float, float, float]:
    sn = graph["start_node"]
    en = graph["end_node"]
    degree = Counter()
    for link in links:
        degree[int(sn[link])] += 1
        degree[int(en[link])] += 1
    vals = np.asarray(list(degree.values()), dtype=float)
    if vals.size == 0:
        return 0.0, 0.0, 0.0
    return float(np.mean(vals == 1)), float(np.mean(vals == 3)), float(np.mean(vals >= 4))


def orientation_entropy_orthogonality_radiality(links: np.ndarray, graph: dict, x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    links = np.asarray(links, dtype=np.int32)
    if len(links) < 3:
        return 0.0, 0.0, 0.0, 0.0
    seg = graph["segments"][links]
    lat0 = float(np.mean(graph["mid_lat"][links]))
    dx = (seg[:, 1, 0] - seg[:, 0, 0]) * KM_LAT * math.cos(math.radians(lat0))
    dy = (seg[:, 1, 1] - seg[:, 0, 1]) * KM_LAT
    theta = np.mod(np.arctan2(dy, dx), np.pi)
    w = np.asarray(graph["length_km"][links], dtype=float)
    bins = np.linspace(0.0, np.pi, 19)
    hist, _ = np.histogram(theta, bins=bins, weights=w)
    p = hist[hist > 0] / max(float(hist.sum()), 1e-9)
    h_theta = float(-(p * np.log(p)).sum() / math.log(18)) if p.size > 1 else 0.0
    # Orthogonality: concentration near two perpendicular modal axes.
    modal = float((bins[np.argmax(hist)] + bins[np.argmax(hist) + 1]) / 2.0) if hist.size else 0.0
    dist0 = np.abs(np.angle(np.exp(1j * 2.0 * (theta - modal)))) / 2.0
    dist90 = np.abs(np.angle(np.exp(1j * 2.0 * (theta - modal - np.pi / 2.0)))) / 2.0
    orth = float(np.average(np.exp(-np.minimum(dist0, dist90) ** 2 / (0.18**2)), weights=np.maximum(w, 1e-6)))
    cx = float(np.average(x[links], weights=np.maximum(w, 1e-6)))
    cy = float(np.average(y[links], weights=np.maximum(w, 1e-6)))
    vx = x[links] - cx
    vy = y[links] - cy
    norm = np.hypot(vx, vy)
    seg_norm = np.hypot(dx, dy)
    ok = (norm > 1e-6) & (seg_norm > 1e-6)
    radial = float(np.average(np.abs((vx[ok] * dx[ok] + vy[ok] * dy[ok]) / (norm[ok] * seg_norm[ok])), weights=np.maximum(w[ok], 1e-6))) if np.any(ok) else 0.0
    sector_hist, _ = np.histogram(np.mod(np.arctan2(vy[ok], vx[ok]), 2 * np.pi), bins=np.linspace(0, 2 * np.pi, 13))
    sector_cov = float(np.mean(sector_hist > 0)) if sector_hist.size else 0.0
    return h_theta, orth, radial, sector_cov


def betweenness_centralization_proxy(links: np.ndarray, graph: dict) -> float:
    sn = graph["start_node"]
    en = graph["end_node"]
    degree = Counter()
    for link in links:
        degree[int(sn[link])] += 1
        degree[int(en[link])] += 1
    vals = np.asarray(list(degree.values()), dtype=float)
    if vals.size < 2:
        return 0.0
    max_degree = float(vals.max())
    return float(np.sum(max_degree - vals) / max((len(vals) - 1) * (len(vals) - 2), 1))


def circuity_proxy(links: np.ndarray, graph: dict, x: np.ndarray, y: np.ndarray) -> float:
    links = np.asarray(links, dtype=np.int32)
    if len(links) < 2:
        return 0.0
    seg_len = np.asarray(graph["length_km"][links], dtype=float)
    sx = x[links]
    sy = y[links]
    span = math.hypot(float(sx.max() - sx.min()), float(sy.max() - sy.min()))
    return float(np.clip(seg_len.sum() / max(span, 1e-6) / max(len(links) ** 0.5, 1.0), 0.0, 10.0))


def substrate_signature(
    event: Episode,
    substrate: np.ndarray,
    graph: dict,
    x: np.ndarray,
    y: np.ndarray,
    buffer_km: float,
) -> dict:
    length = np.asarray(graph["length_km"], dtype=float)
    substrate = np.asarray(substrate, dtype=np.int32)
    total_len = float(length[substrate].sum())
    if len(substrate) == 0 or total_len <= 0:
        base = {f: 0.0 for f in SUBSTRATE_FEATURES}
    else:
        xs = x[substrate]
        ys = y[substrate]
        area = max((float(xs.max() - xs.min()) + buffer_km) * (float(ys.max() - ys.min()) + buffer_km), 1e-6)
        node_ids = set()
        for link in substrate:
            node_ids.add(int(graph["start_node"][link]))
            node_ids.add(int(graph["end_node"][link]))
        p1, p3, p4 = node_degree_stats(substrate, graph)
        alpha = meshedness(substrate, graph)
        h_theta, orth, radial_align, sector_cov = orientation_entropy_orthogonality_radiality(substrate, graph, x, y)
        elong, _ = elongation_and_isotropy(substrate, graph, x, y)
        cb = betweenness_centralization_proxy(substrate, graph)
        tau_tree = float(np.clip((p1 + p3) * (1.0 - min(alpha / 0.12, 1.0)), 0.0, 1.0))
        kappa = circuity_proxy(substrate, graph, x, y)
        base = {
            "rho_L": float(total_len / area),
            "rho_N": float(len(node_ids) / area),
            "p1": p1,
            "p3": p3,
            "p4": p4,
            "alpha": alpha,
            "H_theta": h_theta,
            "O": orth,
            "E_long": elong,
            "R_radial": float(0.55 * radial_align + 0.45 * sector_cov),
            "C_b": cb,
            "tau_tree": tau_tree,
            "kappa": kappa,
        }
    base.update(
        {
            "event_id": event.event_id,
            "day": event.day,
            "start_ts": event.start_ts,
            "end_ts": event.end_ts,
            "peak_ts": event.peak_ts,
            "duration_min": event.duration_min,
            "n_snaps": event.n_snaps,
            "n_links_life": event.n_links_life,
            "peak_cov_km": event.peak_cov_km,
            "buffer_km": buffer_km,
            "substrate_n_links": int(len(substrate)),
            "substrate_length_km": total_len,
            "centroid_x": event.centroid_x,
            "centroid_y": event.centroid_y,
            "substrate_links": " ".join(str(int(x)) for x in substrate),
            "footprint_links": " ".join(str(int(x)) for x in event.footprint_links),
        }
    )
    return base


def robust_rank(values: pd.Series) -> pd.Series:
    vals = values.astype(float)
    lo = float(vals.quantile(0.05))
    hi = float(vals.quantile(0.95))
    if not np.isfinite(hi - lo) or hi <= lo:
        return pd.Series(0.0, index=values.index)
    return ((vals - lo) / (hi - lo)).clip(0.0, 1.0)


def add_substrate_scores(sig: pd.DataFrame) -> pd.DataFrame:
    out = sig.copy()
    for col in SUBSTRATE_FEATURES:
        out[f"{col}_r"] = robust_rank(out[col])
    out["score_grid_like"] = (
        0.34 * out["alpha_r"] + 0.25 * out["p4_r"] + 0.24 * out["O_r"] + 0.17 * out["rho_L_r"]
    )
    out["score_linear_corridor"] = (
        0.48 * out["E_long_r"] + 0.22 * (1.0 - out["alpha_r"]) + 0.18 * (1.0 - out["p4_r"]) + 0.12 * (1.0 - out["rho_N_r"])
    )
    if "radial" in TYPE_ORDER:
        out["score_radial"] = (
            0.42 * out["R_radial_r"] + 0.26 * out["C_b_r"] + 0.18 * out["H_theta_r"] + 0.14 * (1.0 - out["alpha_r"])
        )
    if "tributary" in TYPE_ORDER:
        out["score_tributary"] = (
            0.38 * out["tau_tree_r"] + 0.24 * out["p1_r"] + 0.22 * out["p3_r"] + 0.16 * (1.0 - out["alpha_r"])
        )
    out["score_organic"] = (
        0.34 * out["H_theta_r"] + 0.24 * out["kappa_r"] + 0.22 * (1.0 - out["O_r"]) + 0.20 * (1.0 - out["p4_r"])
    )
    raw_cols = [f"score_{t}" for t in TYPE_ORDER if t != "mixed_chaotic"]
    raw = out[raw_cols].to_numpy(float)
    top = raw.max(axis=1)
    second = np.partition(raw, -2, axis=1)[:, -2] if raw.shape[1] >= 2 else np.zeros(len(out))
    margin = top - second
    out["score_mixed_chaotic"] = np.clip(1.0 - 2.5 * margin, 0.0, 1.0) * (0.4 + 0.6 * out[[f"{c}_r" for c in ["H_theta", "kappa"]]].mean(axis=1))
    score_cols = [f"score_{t}" for t in TYPE_ORDER]
    scores = out[score_cols].to_numpy(float)
    probs = scores / np.maximum(scores.sum(axis=1, keepdims=True), 1e-12)
    for i, typ in enumerate(TYPE_ORDER):
        out[f"substrate_score_{typ}"] = probs[:, i]
    top_idx = np.argmax(probs, axis=1)
    second_prob = np.partition(probs, -2, axis=1)[:, -2] if probs.shape[1] >= 2 else np.zeros(len(out))
    out["dominant_substrate_type"] = [TYPE_ORDER[i] for i in top_idx]
    out["dominant_substrate_score"] = probs[np.arange(len(out)), top_idx]
    out["dominant_score_margin"] = out["dominant_substrate_score"] - second_prob
    # low-support threshold fixed at 1.68x the uniform share (0.28 for six
    # classes) so the flag keeps the same meaning across substrate schemes.
    low_support_threshold = 1.68 / len(TYPE_ORDER)
    out["low_support_type"] = out["dominant_substrate_score"] < low_support_threshold
    return out


def event_substrates_and_signatures(
    episodes: list[Episode],
    graph: dict,
    x: np.ndarray,
    y: np.ndarray,
    tree: cKDTree,
    reliable_idx: np.ndarray,
    neighbors: list[np.ndarray],
    buffer_km: float,
    sensitivity_buffers: list[float],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    main_rows = []
    sens_rows = []
    event_substrates: dict[str, np.ndarray] = {}
    for i, event in enumerate(episodes, 1):
        main_sub = substrate_for_footprint(event.footprint_links, buffer_km, tree, reliable_idx, neighbors, x, y)
        event_substrates[event.event_id] = main_sub
        main_rows.append(substrate_signature(event, main_sub, graph, x, y, buffer_km))
        for b in sensitivity_buffers:
            sub = substrate_for_footprint(event.footprint_links, b, tree, reliable_idx, neighbors, x, y)
            sens_rows.append(substrate_signature(event, sub, graph, x, y, b))
        if i % 500 == 0:
            print(f"substrates: {i}/{len(episodes)}", flush=True)
    main = add_substrate_scores(pd.DataFrame(main_rows))
    sensitivity = pd.DataFrame(sens_rows)
    if not sensitivity.empty:
        sensitivity = add_substrate_scores(sensitivity)
    return main, sensitivity, event_substrates


def dynamic_features_for_links(
    links: np.ndarray,
    rmap: dict[int, float],
    substrate_total_length: float,
    graph: dict,
    x: np.ndarray,
    y: np.ndarray,
    min_t_links: int,
) -> dict:
    links = np.asarray(links, dtype=np.int32)
    length = np.asarray(graph["length_km"], dtype=float)
    if len(links) < min_t_links:
        return {f: 0.0 for f in STATE_FEATURES}
    total_cong = float(length[links].sum())
    comps = connected_components(links, graph)
    comp_lengths = np.asarray([float(length[c].sum()) for c in comps], dtype=float)
    if comp_lengths.size == 0:
        return {f: 0.0 for f in STATE_FEATURES}
    largest = comps[int(np.argmax(comp_lengths))]
    cmax_len = float(comp_lengths.max())
    elong, isotropy = elongation_and_isotropy(largest, graph, x, y)
    ratios = np.asarray([rmap.get(int(link), np.nan) for link in links], dtype=float)
    valid = np.isfinite(ratios)
    if np.any(valid):
        severity = float(np.average(np.clip(1.0 - ratios[valid], 0.0, 1.0), weights=np.maximum(length[links][valid], 1e-6)))
    else:
        severity = 1.0
    rmax = cmax_len / max(total_cong, 1e-9)
    return {
        "A": float(total_cong / max(substrate_total_length, 1e-9)),
        "Nc": float(len(comps)),
        "Cmax": float(cmax_len / max(substrate_total_length, 1e-9)),
        "Rmax": float(rmax),
        "Hc": normalized_entropy(comp_lengths),
        "F": float(1.0 - rmax),
        "Dmax": component_diameter(largest, x, y),
        "B": terminal_link_ratio(largest, graph),
        "Eshape": elong,
        "Cshape": isotropy,
        "alpha_c": meshedness(links, graph),
        "severity": severity,
    }


def build_frame_table(
    episodes: list[Episode],
    day_store: dict[str, DayComponents],
    signatures: pd.DataFrame,
    event_substrates: dict[str, np.ndarray],
    graph: dict,
    x: np.ndarray,
    y: np.ndarray,
    min_t_links: int,
) -> pd.DataFrame:
    length = np.asarray(graph["length_km"], dtype=float)
    sig = signatures.set_index("event_id")
    rows = []
    for i, event in enumerate(episodes, 1):
        day_data = day_store[event.day]
        substrate = event_substrates[event.event_id]
        substrate_len = float(length[substrate].sum())
        times = sorted(
            set(event.t_sorted)
            | ({event.start_t - 1} if event.start_t > 0 else set())
            | ({event.end_t + 1} if event.end_t + 1 < event.day_n_frames else set())
        )
        for t in times:
            active = np.asarray(event.by_t.get(t, []), dtype=np.int32)
            rmap = event.ratios_by_t.get(t, {})
            feat = dynamic_features_for_links(active, rmap, substrate_len, graph, x, y, min_t_links)
            row = {
                "event_id": event.event_id,
                "day": event.day,
                "frame_index": int(t),
                "ts": day_data.ts[t] if 0 <= t < len(day_data.ts) else "",
                "relative_t": int(t - event.start_t),
                "is_anchor_zero": bool(len(active) == 0),
                "n_active_links": int(len(active)),
                "links": " ".join(str(int(link)) for link in active),
                "peak_cov_km": event.peak_cov_km,
                "duration_min": event.duration_min,
                "dominant_substrate_type": sig.loc[event.event_id, "dominant_substrate_type"],
            }
            for typ in TYPE_ORDER:
                row[f"substrate_score_{typ}"] = float(sig.loc[event.event_id, f"substrate_score_{typ}"])
            row.update(feat)
            rows.append(row)
        if i % 500 == 0:
            print(f"frame features: {i}/{len(episodes)}", flush=True)
    return pd.DataFrame(rows)


def normalize_state_features(frames: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    out = frames.copy()
    bounds = {}
    for feature in STATE_FEATURES:
        vals = out[feature].astype(float)
        lo = float(vals.quantile(0.05))
        hi = float(vals.quantile(0.95))
        if not np.isfinite(hi - lo) or hi <= lo:
            lo = float(vals.min())
            hi = float(vals.max())
        if not np.isfinite(hi - lo) or hi <= lo:
            out[f"{feature}_norm"] = 0.0
            bounds[feature] = [lo, hi]
        else:
            out[f"{feature}_norm"] = ((vals - lo) / (hi - lo)).clip(0.0, 1.0)
            bounds[feature] = [lo, hi]
    return out, bounds


def fit_sample(frames: pd.DataFrame, max_active: int, max_zero: int) -> pd.DataFrame:
    active = frames[frames["A"] > 0]
    zero = frames[frames["A"] <= 0]
    if len(active) > max_active:
        active = active.sample(max_active, random_state=77)
    if len(zero) > max_zero:
        zero = zero.sample(max_zero, random_state=78)
    return pd.concat([active, zero], ignore_index=True)


def transition_entropy(labels: np.ndarray, event_ids: np.ndarray, k: int) -> float:
    counts = np.zeros((k, k), dtype=float)
    order = np.lexsort((np.arange(len(labels)), event_ids))
    labels = labels[order]
    event_ids = event_ids[order]
    for i in range(len(labels) - 1):
        if event_ids[i] == event_ids[i + 1]:
            counts[labels[i], labels[i + 1]] += 1
    row_sums = counts.sum(axis=1)
    ent = []
    for row, total in zip(counts, row_sums):
        if total <= 0:
            continue
        p = row[row > 0] / total
        ent.append(float(-(p * np.log(p)).sum() / max(math.log(k), 1e-9)))
    return float(np.mean(ent)) if ent else 0.0


def occupancy_predictive_score(labels: np.ndarray, frames: pd.DataFrame, k: int) -> float:
    tmp = pd.DataFrame({"event_id": frames["event_id"].to_numpy(), "label": labels, "duration_min": frames["duration_min"].to_numpy(float)})
    occ = pd.crosstab(tmp["event_id"], tmp["label"]).reindex(columns=range(k), fill_value=0)
    occ = occ.div(occ.sum(axis=1), axis=0).fillna(0.0)
    y = tmp.groupby("event_id")["duration_min"].first().reindex(occ.index).to_numpy(float)
    if len(occ) < 20 or np.nanstd(y) <= 1e-9:
        return 0.0
    splits = min(5, max(2, len(occ) // 10))
    model = RandomForestRegressor(n_estimators=80, max_depth=6, random_state=91, n_jobs=-1)
    try:
        scores = cross_val_score(model, occ.to_numpy(float), y, cv=KFold(n_splits=splits, shuffle=True, random_state=92), scoring="r2")
        return float(max(np.nanmean(scores), 0.0))
    except Exception:
        return 0.0


def evaluate_k(frames: pd.DataFrame, k_min: int, k_max: int, args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    norm_cols = [f"{f}_norm" for f in STATE_FEATURES]
    sample = fit_sample(frames, args.fit_max_active, args.fit_max_zero)
    x_sample = sample[norm_cols].to_numpy(float)
    x_all = frames[norm_cols].to_numpy(float)
    rows = []
    all_labels_by_k: dict[int, np.ndarray] = {}
    eval_n = min(30_000, len(sample))
    eval_x = sample.sample(eval_n, random_state=93)[norm_cols].to_numpy(float) if eval_n else x_sample
    for k in range(k_min, k_max + 1):
        km = MiniBatchKMeans(n_clusters=k, random_state=100 + k, batch_size=8192, n_init=10, max_iter=180)
        km.fit(x_sample)
        labels_all = km.predict(x_all)
        all_labels_by_k[k] = labels_all
        active = frames["A"].to_numpy(float) > 0
        support = np.bincount(labels_all[active], minlength=k) / max(int(active.sum()), 1)
        active_support = support[support > 0]
        min_active_support = float(active_support.min()) if active_support.size else 0.0
        # Bootstrap stability: compare two independently sampled fits on same eval set.
        n_boot = min(len(sample), max(2000, len(sample) // 2))
        s1 = sample.sample(n_boot, random_state=200 + k)
        s2 = sample.sample(n_boot, random_state=300 + k)
        km1 = MiniBatchKMeans(n_clusters=k, random_state=400 + k, batch_size=8192, n_init=5, max_iter=120).fit(s1[norm_cols].to_numpy(float))
        km2 = MiniBatchKMeans(n_clusters=k, random_state=500 + k, batch_size=8192, n_init=5, max_iter=120).fit(s2[norm_cols].to_numpy(float))
        ari = float(adjusted_rand_score(km1.predict(eval_x), km2.predict(eval_x)))
        trans_ent = transition_entropy(labels_all, frames["event_id"].to_numpy(str), k)
        pred = occupancy_predictive_score(labels_all, frames, k)
        rows.append(
            {
                "K": k,
                "bootstrap_ari": ari,
                "min_active_state_support": min_active_support,
                "n_active_clusters": int(active_support.size),
                "n_zero_or_anchor_clusters": int(k - active_support.size),
                "transition_entropy": trans_ent,
                "recovery_duration_predictive_r2": pred,
            }
        )
        print(f"K={k}: ARI={ari:.3f} support={min_active_support:.3f} transH={trans_ent:.3f} predR2={pred:.3f}", flush=True)
    table = pd.DataFrame(rows)
    best_pred = max(float(table["recovery_duration_predictive_r2"].max()), 1e-9)
    pred_scaled = table["recovery_duration_predictive_r2"] / best_pred
    support_scaled = np.clip(table["min_active_state_support"] / 0.01, 0.0, 1.0)
    ent_ok = 1.0 - np.abs(table["transition_entropy"] - 0.45) / 0.45
    table["composite_score"] = 0.35 * table["bootstrap_ari"] + 0.25 * pred_scaled + 0.20 * support_scaled + 0.20 * ent_ok.clip(0.0, 1.0)
    pass_mask = (
        (table["bootstrap_ari"] >= 0.75)
        & (table["min_active_state_support"] >= 0.01)
        & (table["transition_entropy"].between(0.08, 0.95))
        & (table["recovery_duration_predictive_r2"] >= 0.95 * best_pred)
    )
    if pass_mask.any():
        selected_k = int(table.loc[pass_mask, "K"].min())
        reason = "smallest_K_passing_thresholds"
    else:
        selected_k = int(table.loc[table["composite_score"].idxmax(), "K"])
        reason = "fallback_best_score"
    return table, {"selected_k": selected_k, "selection_reason": reason, "labels_by_k": all_labels_by_k}


def state_tags(catalog: pd.DataFrame) -> dict[str, str]:
    tags = {}
    med = catalog.set_index("state")
    for state, row in med.iterrows():
        if state == "S0":
            tags[state] = "weak_or_uncongested"
            continue
        vals = row.to_dict()
        scores = {
            "scattered_hotspots": vals["Nc_norm"] + vals["Hc_norm"] + vals["F_norm"] - 0.4 * vals["A_norm"],
            "dominant_giant_cluster": vals["A_norm"] + vals["Cmax_norm"] + vals["Rmax_norm"],
            "residual_corridor": vals["Eshape_norm"] + vals["Rmax_norm"] + vals["B_norm"],
            "meshed_compact_cluster": vals["alpha_c_norm"] + vals["Cshape_norm"] + vals["A_norm"],
            "severe_widespread": vals["A_norm"] + vals["severity_norm"] + vals["Dmax_norm"],
            "fragmented_recovery": vals["F_norm"] + vals["Hc_norm"] + vals["severity_norm"],
        }
        tags[state] = max(scores, key=scores.get)
    return tags


def assign_states(frames: pd.DataFrame, k_selected: int, args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    norm_cols = [f"{f}_norm" for f in STATE_FEATURES]
    sample = fit_sample(frames, args.fit_max_active, args.fit_max_zero)
    km = MiniBatchKMeans(n_clusters=k_selected, random_state=42, batch_size=8192, n_init=30, max_iter=240)
    km.fit(sample[norm_cols].to_numpy(float))
    out = frames.copy()
    out["cluster"] = km.predict(out[norm_cols].to_numpy(float))
    med = out.groupby("cluster")[[*STATE_FEATURES, *norm_cols]].median()
    tmp = med.copy()
    s0_cluster = int((tmp["A"] + tmp["severity"]).idxmin())
    remaining = [c for c in sorted(med.index) if int(c) != s0_cluster]
    remaining = sorted(remaining, key=lambda c: float(med.loc[c, "A"] + med.loc[c, "severity"]))
    mapping = {s0_cluster: "S0"}
    for i, cluster in enumerate(remaining, 1):
        mapping[int(cluster)] = f"S{i}"
    out["state"] = out["cluster"].map(mapping)
    out["state_index"] = out["state"].str.replace("S", "", regex=False).astype(int)
    catalog = out.groupby("state")[[*STATE_FEATURES, *norm_cols]].median().reset_index()
    catalog["state_index"] = catalog["state"].str.replace("S", "", regex=False).astype(int)
    catalog = catalog.sort_values("state_index")
    tags = state_tags(catalog)
    catalog["state_tag"] = catalog["state"].map(tags)
    catalog["support_n"] = catalog["state"].map(out["state"].value_counts()).fillna(0).astype(int)
    catalog["support_fraction"] = catalog["support_n"] / max(len(out), 1)
    meta = {
        "algorithm": "MiniBatchKMeans",
        "n_clusters": int(k_selected),
        "features": STATE_FEATURES,
        "normalization": "global robust 5-95 percentile min-max clipping",
        "cluster_to_state": {str(k): v for k, v in mapping.items()},
        "state_tags": tags,
        "clustering_features": norm_cols,
        "excluded_from_clustering": ["phase", "orientation_nnd", "loop_area"],
    }
    return out, catalog, meta


def assign_phase(frames: pd.DataFrame) -> pd.DataFrame:
    out = frames.copy()
    out["phase"] = "residual"
    for event_id, idx in out.groupby("event_id").groups.items():
        part = out.loc[idx].sort_values("frame_index")
        a = part["A"].to_numpy(float)
        if len(a) == 0:
            continue
        smooth = gaussian_filter1d(a, sigma=1.0, mode="nearest") if len(a) >= 4 else a
        peak_i = int(np.argmax(smooth))
        peak = max(float(smooth[peak_i]), 1e-9)
        phases = []
        active_seen = False
        for i, val in enumerate(smooth):
            if val <= 0.01 * peak and not active_seen:
                phases.append("onset")
            elif i < peak_i:
                active_seen = True
                phases.append("growth")
            elif abs(val - peak) <= 0.08 * peak:
                active_seen = True
                phases.append("peak_plateau")
            elif i > peak_i and val > 0.12 * peak:
                phases.append("recovery")
            else:
                phases.append("residual")
        out.loc[part.index, "phase"] = phases
    return out


def transition_probabilities(frames: pd.DataFrame, state_order: list[str]) -> pd.DataFrame:
    idx = {s: i for i, s in enumerate(state_order)}
    groups = ["overall"]
    groups.extend([f"type:{t}" for t in TYPE_ORDER])
    groups.extend([f"score_high:{t}" for t in TYPE_ORDER])
    counts: dict[tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros((len(state_order), len(state_order)), dtype=float))
    for _, part in frames.sort_values(["event_id", "frame_index"]).groupby("event_id", sort=False):
        states = part["state"].to_numpy(str)
        phases = part["phase"].to_numpy(str)
        dom = str(part["dominant_substrate_type"].iloc[0])
        score_vals = {t: float(part[f"substrate_score_{t}"].iloc[0]) for t in TYPE_ORDER}
        high_types = [t for t, score in score_vals.items() if score >= frames[f"substrate_score_{t}"].quantile(0.67)]
        for i in range(len(part) - 1):
            src, dst = states[i], states[i + 1]
            if src not in idx or dst not in idx:
                continue
            phase = phases[i]
            targets = ["overall", f"type:{dom}", *[f"score_high:{t}" for t in high_types]]
            for group in targets:
                counts[(group, phase)][idx[src], idx[dst]] += 1
                counts[(group, "all")][idx[src], idx[dst]] += 1
    rows = []
    for (group, phase), mat in counts.items():
        row_sums = mat.sum(axis=1, keepdims=True)
        prob = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0)
        for i, src in enumerate(state_order):
            for j, dst in enumerate(state_order):
                rows.append(
                    {
                        "group": group,
                        "phase": phase,
                        "from_state": src,
                        "to_state": dst,
                        "count": int(mat[i, j]),
                        "probability": float(prob[i, j]),
                    }
                )
    return pd.DataFrame(rows)


def transition_matrix(trans: pd.DataFrame, group: str, phase: str, state_order: list[str], value: str = "probability") -> np.ndarray:
    mat = np.zeros((len(state_order), len(state_order)), dtype=float)
    idx = {s: i for i, s in enumerate(state_order)}
    part = trans[(trans["group"] == group) & (trans["phase"] == phase)]
    for row in part.itertuples(index=False):
        mat[idx[row.from_state], idx[row.to_state]] = float(getattr(row, value))
    return mat


def substrate_summary(frames: pd.DataFrame, signatures: pd.DataFrame, trans: pd.DataFrame, state_order: list[str]) -> pd.DataFrame:
    rows = []
    sig = signatures.set_index("event_id")
    for typ in TYPE_ORDER:
        events = sig[sig["dominant_substrate_type"] == typ].index.tolist()
        part = frames[frames["event_id"].isin(events)]
        group = f"type:{typ}"
        counts_rec = transition_matrix(trans, group, "recovery", state_order, "count")
        probs_rec = transition_matrix(trans, group, "recovery", state_order, "probability")
        if len(part):
            occ = part["state"].value_counts(normalize=True).to_dict()
        else:
            occ = {}
        weights = counts_rec.sum(axis=1)
        direct_return = float(np.average(probs_rec[:, 0], weights=weights)) if weights.sum() > 0 else float("nan")
        rows.append(
            {
                "substrate_type": typ,
                "n_events": int(len(events)),
                "n_frames": int(len(part)),
                "mean_dominant_score": float(sig.loc[events, "dominant_substrate_score"].mean()) if events else float("nan"),
                "direct_recovery_return_to_S0": direct_return,
                "dominant_state": max(occ, key=occ.get) if occ else "",
                **{f"occupancy_{s}": float(occ.get(s, 0.0)) for s in state_order},
            }
        )
    return pd.DataFrame(rows)


def sample_links(links: Iterable[int], max_n: int, rng_seed: int) -> np.ndarray:
    arr = np.asarray(list(links), dtype=np.int32)
    if len(arr) <= max_n:
        return arr
    rng = np.random.default_rng(rng_seed)
    return np.sort(rng.choice(arr, size=max_n, replace=False))


def add_lines(ax: plt.Axes, graph: dict, links: Iterable[int], color: str, lw: float, alpha: float, zorder: int = 1, max_segments: int = 4000) -> None:
    link_arr = np.asarray(list(links) if not isinstance(links, np.ndarray) else links, dtype=np.int32)
    arr = sample_links(link_arr, max_segments, len(link_arr))
    if len(arr) == 0:
        return
    ax.add_collection(LineCollection(graph["segments"][arr], colors=color, linewidths=lw, alpha=alpha, zorder=zorder))


def style_local_map(ax: plt.Axes, graph: dict, links: np.ndarray) -> None:
    if len(links) == 0:
        ax.axis("off")
        return
    seg = graph["segments"][links]
    xs = seg[:, :, 0].ravel()
    ys = seg[:, :, 1].ravel()
    pad_x = max((xs.max() - xs.min()) * 0.08, 0.002)
    pad_y = max((ys.max() - ys.min()) * 0.08, 0.002)
    ax.set_xlim(float(xs.min() - pad_x), float(xs.max() + pad_x))
    ax.set_ylim(float(ys.min() - pad_y), float(ys.max() + pad_y))
    ax.set_aspect(1 / math.cos(math.radians(float(ys.mean()))))
    ax.set_xticks([])
    ax.set_yticks([])


def plot_k_selection(k_table: pd.DataFrame, selected_k: int, out_dir: pathlib.Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    for col, label in [
        ("bootstrap_ari", "bootstrap ARI"),
        ("min_active_state_support", "min active support"),
        ("transition_entropy", "transition entropy"),
        ("recovery_duration_predictive_r2", "duration R2"),
        ("composite_score", "composite"),
    ]:
        ax.plot(k_table["K"], k_table[col], marker="o", label=label)
    ax.axvline(selected_k, color="black", lw=1.5, ls="--", label=f"selected K={selected_k}")
    ax.set_xlabel("K")
    ax.set_ylabel("score")
    ax.set_title("State-number selection")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "state_k_selection.png")
    plt.close(fig)


def plot_signature_atlas(signatures: pd.DataFrame, out_dir: pathlib.Path) -> None:
    reps = []
    for typ in TYPE_ORDER:
        part = signatures.sort_values(f"substrate_score_{typ}", ascending=False).head(1)
        if len(part):
            row = part.iloc[0].to_dict()
            row["atlas_type"] = typ
            row["low_support"] = bool(row[f"substrate_score_{typ}"] < 0.28)
            reps.append(row)
    rep = pd.DataFrame(reps)
    features = SUBSTRATE_FEATURES
    vals = rep[features].copy()
    ranks = signatures.set_index("event_id")
    for col in features:
        ranks[f"{col}_rank"] = robust_rank(ranks[col])
        vals[col] = ranks[f"{col}_rank"].reindex(rep["event_id"]).to_numpy(float)
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=160)
    im = ax.imshow(vals.to_numpy(float), cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(rep)), [f"{r.atlas_type}\n{r.event_id}" for r in rep.itertuples(index=False)], fontsize=8)
    ax.set_xticks(range(len(features)), features, rotation=35, ha="right")
    ax.set_title("Road-substrate morphology signature atlas")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(out_dir / "road_substrate_signature_atlas.png")
    plt.close(fig)


def plot_state_atlas(frames: pd.DataFrame, catalog: pd.DataFrame, graph: dict, event_substrates: dict[str, np.ndarray], out_dir: pathlib.Path, plot_max_segments: int) -> None:
    state_order = catalog["state"].tolist()
    n = len(state_order)
    cols = min(4, n)
    rows = int(math.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.6 * rows), dpi=165)
    axes = np.atleast_1d(axs).ravel()
    norm_cols = [f"{f}_norm" for f in STATE_FEATURES]
    med = catalog.set_index("state")[norm_cols]
    for ax, state in zip(axes, state_order):
        part = frames[frames["state"] == state].copy()
        if part.empty:
            ax.axis("off")
            continue
        target = med.loc[state].to_numpy(float)
        vals = part[norm_cols].to_numpy(float)
        part["dist"] = np.sqrt(np.sum((vals - target) ** 2, axis=1))
        row = part.sort_values(["dist", "peak_cov_km"], ascending=[True, False]).iloc[0]
        substrate = event_substrates.get(row.event_id, np.array([], dtype=np.int32))
        active = np.asarray([int(x) for x in str(row.links).split() if x], dtype=np.int32)
        add_lines(ax, graph, substrate, "#cbd5e1", 0.55, 0.65, max_segments=plot_max_segments)
        add_lines(ax, graph, active, "#dc2626", 1.6, 0.95, zorder=3, max_segments=plot_max_segments)
        style_local_map(ax, graph, substrate if len(substrate) else active)
        tag = catalog[catalog["state"] == state]["state_tag"].iloc[0]
        ax.set_title(f"{state}: {tag}\n{row.event_id} {row.ts}", fontsize=8)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Learned congestion morphology states: real frame examples", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "learned_state_atlas_real_examples.png")
    plt.close(fig)


def draw_transition_network(ax: plt.Axes, mat: np.ndarray, state_order: list[str], title: str, color: str = "#111827") -> None:
    angles = np.linspace(0, 2 * np.pi, len(state_order), endpoint=False) + np.pi / 2
    pos = {s: np.array([math.cos(a), math.sin(a)]) for s, a in zip(state_order, angles)}
    for state in state_order:
        xy = pos[state]
        ax.scatter([xy[0]], [xy[1]], s=420, color="#e5e7eb", edgecolor="#111827", lw=0.8, zorder=4)
        ax.text(xy[0], xy[1], state, ha="center", va="center", fontsize=8, fontweight="bold", zorder=5)
    for i, src in enumerate(state_order):
        for j, dst in enumerate(state_order):
            p = mat[i, j]
            if i == j or p < 0.08:
                continue
            a, b = pos[src], pos[dst]
            patch = FancyArrowPatch(
                a,
                b,
                arrowstyle="-|>",
                mutation_scale=10,
                lw=0.5 + 4.0 * p,
                alpha=0.72,
                color=color,
                connectionstyle="arc3,rad=0.16",
            )
            ax.add_patch(patch)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.25, 1.25)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.axis("off")


def plot_transition_figures(trans: pd.DataFrame, state_order: list[str], out_dir: pathlib.Path) -> None:
    mat = transition_matrix(trans, "overall", "all", state_order)
    fig, ax = plt.subplots(figsize=(7.5, 7), dpi=165)
    draw_transition_network(ax, mat, state_order, "Global state-transition network")
    fig.tight_layout()
    fig.savefig(out_dir / "global_state_transition_network.png")
    plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(13, 8), dpi=165)
    colors = {
        "onset": "#2563eb",
        "growth": "#111827",
        "peak_plateau": "#7c3aed",
        "recovery": "#dc2626",
        "residual": "#b45309",
    }
    for ax, phase in zip(axs.ravel(), PHASE_ORDER):
        mat = transition_matrix(trans, "overall", phase, state_order)
        draw_transition_network(ax, mat, state_order, phase, colors[phase])
    axs.ravel()[-1].axis("off")
    fig.suptitle("Phase-specific transition networks", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "phase_specific_transition_networks.png")
    plt.close(fig)


def plot_substrate_modulation(summary: pd.DataFrame, out_dir: pathlib.Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), dpi=165)
    x = np.arange(len(summary))
    colors = [TYPE_COLORS[t] for t in summary["substrate_type"]]
    axs[0].bar(x, summary["n_events"], color=colors)
    axs[0].set_xticks(x, summary["substrate_type"], rotation=30, ha="right")
    axs[0].set_ylabel("event count")
    axs[0].set_title("Dominant event-substrate type support")
    axs[0].grid(axis="y", alpha=0.25)
    axs[1].bar(x, summary["direct_recovery_return_to_S0"], color=colors)
    axs[1].set_xticks(x, summary["substrate_type"], rotation=30, ha="right")
    axs[1].set_ylabel("Pr(recovery transition to S0)")
    axs[1].set_ylim(0, 1)
    axs[1].set_title("Recovery return differs by substrate")
    axs[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "substrate_modulation_summary.png")
    plt.close(fig)


def plot_event_lifecycles(frames: pd.DataFrame, signatures: pd.DataFrame, out_dir: pathlib.Path) -> None:
    reps = []
    for typ in TYPE_ORDER:
        part = signatures.sort_values(f"substrate_score_{typ}", ascending=False).head(1)
        if len(part):
            reps.append(str(part.iloc[0]["event_id"]))
    reps = list(dict.fromkeys(reps))[:6]
    if not reps:
        return
    state_order = sorted(frames["state"].unique(), key=lambda s: int(s[1:]))
    colors = dict(zip(state_order, plt.cm.tab20(np.linspace(0, 1, len(state_order)))))
    fig, axs = plt.subplots(len(reps), 1, figsize=(12, 1.9 * len(reps)), dpi=160, sharex=False)
    axes = np.atleast_1d(axs)
    for ax, event_id in zip(axes, reps):
        part = frames[frames["event_id"] == event_id].sort_values("frame_index")
        t = part["relative_t"].to_numpy(float) * FRAME_MINUTES
        ax.plot(t, part["A"], color="#111827", lw=1.4)
        for row in part.itertuples(index=False):
            ax.axvspan(row.relative_t * FRAME_MINUTES - 2.5, row.relative_t * FRAME_MINUTES + 2.5, color=colors[row.state], alpha=0.32)
        typ = signatures.set_index("event_id").loc[event_id, "dominant_substrate_type"]
        ax.set_title(f"{event_id} | {typ}", fontsize=8.5, loc="left")
        ax.set_ylabel("A")
        ax.grid(alpha=0.18)
    axes[-1].set_xlabel("minutes from event onset")
    fig.suptitle("Representative event lifecycle state sequences", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "event_lifecycle_state_examples.png")
    plt.close(fig)


def plot_substrate_type_map(signatures: pd.DataFrame, graph: dict, event_substrates: dict[str, np.ndarray], out_dir: pathlib.Path, plot_max_segments: int) -> None:
    fig, ax = plt.subplots(figsize=(11, 7), dpi=180)
    all_links = np.arange(len(graph["link_ids"]))
    add_lines(ax, graph, all_links, "#d1d5db", 0.06, 0.28, max_segments=plot_max_segments * 4)
    reps = []
    for typ in TYPE_ORDER:
        part = signatures.sort_values(f"substrate_score_{typ}", ascending=False).head(1)
        if len(part):
            reps.append(part.iloc[0])
    for row in reps:
        links = event_substrates.get(str(row.event_id), np.array([], dtype=np.int32))
        add_lines(ax, graph, links, TYPE_COLORS[str(row.dominant_substrate_type)], 0.75, 0.8, zorder=3, max_segments=plot_max_segments)
        ax.scatter([], [], color=TYPE_COLORS[str(row.dominant_substrate_type)], label=f"{row.dominant_substrate_type}: {row.event_id}")
    finite = np.isfinite(graph["mid_lon"]) & np.isfinite(graph["mid_lat"])
    ax.set_xlim(float(np.min(np.asarray(graph["mid_lon"])[finite])) - 0.01, float(np.max(np.asarray(graph["mid_lon"])[finite])) + 0.01)
    ax.set_ylim(float(np.min(np.asarray(graph["mid_lat"])[finite])) - 0.01, float(np.max(np.asarray(graph["mid_lat"])[finite])) + 0.01)
    ax.set_aspect(1 / math.cos(math.radians(float(np.nanmean(graph["mid_lat"])))))
    ax.set_title("Representative event-specific substrate types on Singapore road network")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.12)
    fig.tight_layout()
    fig.savefig(out_dir / "substrate_type_map_by_event.png")
    plt.close(fig)


def write_outputs(
    out_dir: pathlib.Path,
    signatures: pd.DataFrame,
    sensitivity: pd.DataFrame,
    frames: pd.DataFrame,
    catalog: pd.DataFrame,
    k_table: pd.DataFrame,
    trans: pd.DataFrame,
    summary: pd.DataFrame,
    payload: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    signatures.drop(columns=["substrate_links", "footprint_links"], errors="ignore").to_csv(out_dir / "event_substrate_signatures.csv", index=False)
    if not sensitivity.empty:
        sensitivity.drop(columns=["substrate_links", "footprint_links"], errors="ignore").to_csv(out_dir / "buffer_sensitivity_signatures.csv", index=False)
    keep_cols = [
        "event_id",
        "day",
        "frame_index",
        "ts",
        "relative_t",
        "is_anchor_zero",
        "n_active_links",
        "dominant_substrate_type",
        *[f"substrate_score_{t}" for t in TYPE_ORDER],
        *STATE_FEATURES,
        *[f"{f}_norm" for f in STATE_FEATURES],
        "cluster",
        "state",
        "state_index",
        "phase",
        "peak_cov_km",
        "duration_min",
    ]
    with gzip.open(out_dir / "frame_state_table.csv.gz", "wt", encoding="utf-8", newline="") as f:
        frames[keep_cols].to_csv(f, index=False)
    catalog.to_csv(out_dir / "state_catalog.csv", index=False)
    k_table.to_csv(out_dir / "k_selection.csv", index=False)
    trans.to_csv(out_dir / "transition_probabilities.csv", index=False)
    summary.to_csv(out_dir / "substrate_transition_summary.csv", index=False)
    (out_dir / "state_pipeline_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest()
    raw_root = choose_raw_root(manifest, args.raw_root)
    days = processed_days(manifest, args.days, args.max_days)
    sensitivity_buffers = [float(x) for x in args.sensitivity_buffers.split(",") if x.strip()]
    graph, v_ff = load_graph_vff()
    x, y, _, _ = projected_xy(graph)
    reliable = np.isfinite(v_ff) & (v_ff > 0)
    reliable_idx = np.flatnonzero(reliable).astype(np.int32)
    tree = cKDTree(np.column_stack([x[reliable_idx], y[reliable_idx]]))
    neighbors = build_link_neighbors(graph)

    print(f"days={len(days)} raw_root={raw_root} frames_source={args.frames_source}", flush=True)
    episodes, day_store, recon_stats = reconstruct_episodes(days, graph, v_ff, raw_root, args, tree, reliable_idx, neighbors, x, y)
    if not episodes:
        raise RuntimeError("No episodes reconstructed.")
    signatures, sensitivity, event_substrates = event_substrates_and_signatures(
        episodes, graph, x, y, tree, reliable_idx, neighbors, args.buffer_km, sensitivity_buffers
    )
    frames = build_frame_table(episodes, day_store, signatures, event_substrates, graph, x, y, args.min_t_links)
    frames, norm_bounds = normalize_state_features(frames)
    k_table, k_meta = evaluate_k(frames, args.k_min, args.k_max, args)
    frames, catalog, state_meta = assign_states(frames, int(k_meta["selected_k"]), args)
    frames = assign_phase(frames)
    state_order = catalog["state"].tolist()
    trans = transition_probabilities(frames, state_order)
    substrate_trans_summary = substrate_summary(frames, signatures, trans, state_order)

    payload = {
        "idea": "event-specific road-substrate signatures modulate data-driven congestion morphology state transitions",
        "days": days,
        "n_days": len(days),
        "raw_root": str(raw_root) if raw_root else None,
        "reconstruction": recon_stats,
        "n_episodes": int(len(episodes)),
        "n_frame_states": int(len(frames)),
        "buffer_km": args.buffer_km,
        "sensitivity_buffers_km": sensitivity_buffers,
        "state_features": STATE_FEATURES,
        "substrate_features": SUBSTRATE_FEATURES,
        "substrate_types": TYPE_ORDER,
        "k_selection": {k: v for k, v in k_meta.items() if k != "labels_by_k"},
        "state_learning": state_meta,
        "normalization_bounds": norm_bounds,
        "excluded_variables": ["orientation_nnd", "loop_area", "phase_from_clustering"],
        "outputs": {
            "tables": [
                "event_substrate_signatures.csv",
                "frame_state_table.csv.gz",
                "state_catalog.csv",
                "k_selection.csv",
                "transition_probabilities.csv",
                "substrate_transition_summary.csv",
            ],
            "figures": [
                "state_k_selection.png",
                "road_substrate_signature_atlas.png",
                "learned_state_atlas_real_examples.png",
                "global_state_transition_network.png",
                "phase_specific_transition_networks.png",
                "substrate_modulation_summary.png",
                "event_lifecycle_state_examples.png",
                "substrate_type_map_by_event.png",
            ],
        },
    }

    write_outputs(args.out, signatures, sensitivity, frames, catalog, k_table, trans, substrate_trans_summary, payload)
    plot_k_selection(k_table, int(k_meta["selected_k"]), args.out)
    plot_signature_atlas(signatures, args.out)
    plot_state_atlas(frames, catalog, graph, event_substrates, args.out, args.plot_max_segments)
    plot_transition_figures(trans, state_order, args.out)
    plot_substrate_modulation(substrate_trans_summary, args.out)
    plot_event_lifecycles(frames, signatures, args.out)
    plot_substrate_type_map(signatures, graph, event_substrates, args.out, args.plot_max_segments)
    print(json.dumps({"n_episodes": len(episodes), "n_frame_states": len(frames), "selected_k": int(k_meta["selected_k"]), "out": str(args.out)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
