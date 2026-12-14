"""Road-network signatures of each event's local network (Supplementary Notes 4, 5).

Reads the road graph inside a window around each reconstructed event and
computes the seven descriptors of Supplementary Note 4 and the continuous
meshedness alpha (main-text Eq. 7):

  sig_H_theta     entropy of length-weighted link bearings over 36 half-circle
                  bins, divided by log 36
  sig_single_dir  bearing mass within 15 degrees of the modal direction
  sig_ortho       bearing mass within 15 degrees of the modal direction or its
                  perpendicular
  sig_elong       E = 1 - lambda_2 / lambda_1 of the length-weighted covariance
                  of link midpoints
  sig_radiality   length-weighted mean |cos(theta_i - phi_i)|, phi_i pointing
                  from the window centroid to the link midpoint, midpoints
                  more than 50 m from the centroid only
  sig_mesh        min(alpha / 0.20, 1), the meshedness feature of the templates
  junc_per_km     degree-three-or-higher junctions per kilometre
  alpha_raw       (E - N + C) / (2N - 5) over all components, for N >= 3

Two windows are measured in one reconstruction pass:

  footprint  the 0.5 km buffer around the event's lifetime footprint (main
             analysis) -> event_substrate_signatures.csv
  onset      discs of radius 0.3, 0.5, 0.8 and 1.0 km around the
             length-weighted centroid of the event's first active frame
             (Supplementary Note 5) -> onset_window_signatures.csv

`sig_branch` is written as min(junc_per_km / d_b, 1) with d_b the corpus's
25th percentile of junction density; the classification does not use it and
recomputes the branch axis from junc_per_km. Network classes are assigned
afterwards by `python -m analysis.classify_substrate` (cle/substrate.py).

Events are reconstructed from the raw speed-band snapshots by
run_state_pipeline.reconstruct_episodes with a lifetime minimum of 10
congested links (Methods). Needs LTA_CLE_ROOT (road graph, free-flow speeds)
and LTA_TRAFFIC_SPEED_BANDS (raw snapshots); neither is distributed.

    python paper_visuals/pipeline/state/substrate_signatures.py --out DIR
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PROJECT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "pipeline/state"))
import run_state_pipeline as rsp  # noqa: E402

KM_LAT = 111.32
ALPHA_REF = 0.20
NBINS = 36
TOL = math.pi / 12
MIN_LINKS_LIFE = 10
BRANCH_PERCENTILE = 25
ONSET_RADII_KM = [0.3, 0.5, 0.8, 1.0]
AXES = ["sig_elong", "sig_H_theta", "sig_single_dir", "sig_ortho", "sig_radiality"]


def link_bearings(graph: dict) -> np.ndarray:
    """End-to-end bearing of every link in [0, pi), from segment polylines."""
    segs = graph["segments"]
    lat_ref = float(np.nanmean(np.asarray(graph["mid_lat"], dtype=float)))
    cosl = math.cos(math.radians(lat_ref))
    th = np.zeros(len(segs), dtype=float)
    for i, poly in enumerate(segs):
        p = np.asarray(poly, dtype=float)
        dx = (p[-1, 0] - p[0, 0]) * KM_LAT * cosl
        dy = (p[-1, 1] - p[0, 1]) * KM_LAT
        th[i] = math.atan2(dy, dx) % math.pi
    return th


def substrate_alpha(
    links: np.ndarray, sn: np.ndarray, en: np.ndarray
) -> tuple[float, int, int, int]:
    """Meshedness alpha = (E - N + C)/(2N - 5) plus junction count (deg>=3)."""
    parent: dict[int, int] = {}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    deg: dict[int, int] = {}
    for l in links:
        a, b = int(sn[l]), int(en[l])
        for node in (a, b):
            parent.setdefault(node, node)
            deg[node] = deg.get(node, 0) + 1
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    n_nodes = len(parent)
    n_edges = len(links)
    n_comp = len({find(a) for a in parent})
    denom = 2 * n_nodes - 5
    alpha = (n_edges - n_nodes + n_comp) / denom if denom > 0 else 0.0
    junctions = sum(1 for d in deg.values() if d >= 3)
    return max(0.0, alpha), n_nodes, n_comp, junctions


def descriptors(
    links: np.ndarray, graph: dict, th: np.ndarray, x: np.ndarray, y: np.ndarray
) -> dict:
    links = np.asarray(links, dtype=np.int32)
    length = np.asarray(graph["length_km"], dtype=float)[links]
    L = float(length.sum())
    if len(links) < 4 or L <= 0:
        return {}
    w = length / L
    bear = th[links]

    hist = np.zeros(NBINS)
    idx = np.minimum((bear / math.pi * NBINS).astype(int), NBINS - 1)
    np.add.at(hist, idx, w)
    p = hist / max(hist.sum(), 1e-12)
    nz = p[p > 0]
    H_theta = float(-(nz * np.log(nz)).sum() / math.log(NBINS))
    ang = (np.arange(NBINS) + 0.5) * math.pi / NBINS
    a1ang = ang[int(np.argmax(hist))]

    def mass_near(target: float) -> float:
        d = np.abs((ang - target + math.pi / 2) % math.pi - math.pi / 2)
        return float(p[d <= TOL].sum())

    single = mass_near(a1ang)
    ortho = single + mass_near(a1ang + math.pi / 2)

    px, py = x[links], y[links]
    cx = float(np.average(px, weights=w))
    cy = float(np.average(py, weights=w))
    pts = np.column_stack([px - cx, py - cy])
    cov = np.cov(pts.T, aweights=w)
    ev = np.clip(np.linalg.eigvalsh(cov), 1e-12, None)
    elong = float(1.0 - ev[0] / ev[1])

    rn = np.linalg.norm(pts, axis=1)
    ok = rn > 0.05
    if ok.sum() > 10:
        phi = np.arctan2(pts[ok, 1], pts[ok, 0])
        radiality = float(np.average(np.abs(np.cos(bear[ok] - phi)), weights=w[ok]))
    else:
        radiality = 0.0

    alpha, n_nodes, n_comp, junctions = substrate_alpha(
        links, graph["start_node"], graph["end_node"]
    )
    return {
        "length_km": L,
        "n_links": int(len(links)),
        "sig_elong": elong,
        "sig_H_theta": H_theta,
        "sig_single_dir": single,
        "sig_ortho": ortho,
        "sig_radiality": radiality,
        "alpha_raw": alpha,
        "junc_per_km": junctions / L,
        "n_nodes": n_nodes,
        "n_components": n_comp,
    }


def weighted_centroid(
    links: np.ndarray, length: np.ndarray, x: np.ndarray, y: np.ndarray
) -> tuple[float, float]:
    w = length[links]
    w = w / max(w.sum(), 1e-9)
    return float(np.average(x[links], weights=w)), float(
        np.average(y[links], weights=w)
    )


def footprint_row(
    ep,
    day: str,
    buffer_km: float,
    graph: dict,
    th: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    tree: cKDTree,
    reliable: np.ndarray,
    neighbours: list,
) -> dict | None:
    """Signatures of the 0.5 km buffer around the event's lifetime footprint."""
    sub = rsp.substrate_for_footprint(
        ep.footprint_links, buffer_km, tree, reliable, neighbours, x, y
    )
    d = descriptors(sub, graph, th, x, y)
    if not d:
        return None
    sub_len = float(np.asarray(graph["length_km"], dtype=float)[sub].sum())
    return {
        "event_id": ep.event_id,
        "day": day,
        **d,
        "start_ts": ep.start_ts,
        "end_ts": ep.end_ts,
        "peak_ts": ep.peak_ts,
        "n_snaps": int(ep.n_snaps),
        "n_links_life": int(ep.n_links_life),
        "peak_cov_km": float(ep.peak_cov_km),
        "duration_min": float(ep.duration_min),
        "centroid_x": float(ep.centroid_x),
        "centroid_y": float(ep.centroid_y),
        "buffer_km": float(buffer_km),
        "substrate_n_links": int(len(sub)),
        "substrate_length_km": sub_len,
    }


def onset_row(
    ep,
    day: str,
    graph: dict,
    th: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    all_tree: cKDTree,
) -> dict | None:
    """Signatures of fixed-radius discs around the first active frame.

    The disc reads every link midpoint of the road graph, not only links with
    a usable free-flow speed: the window is a property of the road network.
    """
    length = np.asarray(graph["length_km"], dtype=float)
    ts = sorted(t for t, ls in ep.by_t.items() if len(ls))
    if not ts:
        return None
    onset = np.asarray(ep.by_t[ts[0]], dtype=np.int32)
    ax, ay = weighted_centroid(onset, length, x, y)
    peak_t = max(ts, key=lambda t: length[np.asarray(ep.by_t[t], dtype=np.int32)].sum())
    px, py = weighted_centroid(
        np.asarray(ep.by_t[peak_t], dtype=np.int32), length, x, y
    )
    row = {
        "event_id": ep.event_id,
        "day": day,
        "onset_x": ax,
        "onset_y": ay,
        "onset_n_links": int(len(onset)),
        "onset_len_km": float(length[onset].sum()),
        "peak_x": px,
        "peak_y": py,
        "onset_to_peak_km": float(np.hypot(px - ax, py - ay)),
    }
    for r in ONSET_RADII_KM:
        win = np.asarray(all_tree.query_ball_point([ax, ay], r), dtype=np.int32)
        row.update(disc_columns(win, f"r{r}", graph, th, x, y))
    return row


def disc_columns(
    win: np.ndarray,
    prefix: str,
    graph: dict,
    th: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> dict:
    d = descriptors(win, graph, th, x, y) if len(win) >= 4 else {}
    if not d:
        return {f"{prefix}_alpha": np.nan, f"{prefix}_n_links": int(len(win))}
    out = {
        f"{prefix}_alpha": d["alpha_raw"],
        f"{prefix}_n_links": d["n_links"],
        f"{prefix}_length_km": d["length_km"],
        f"{prefix}_junc_per_km": d["junc_per_km"],
    }
    out.update({f"{prefix}_{k}": d[k] for k in AXES})
    return out


def finish_footprint_table(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["sig_mesh"] = np.clip(df["alpha_raw"] / ALPHA_REF, 0.0, 1.0)
    d_b = float(np.percentile(df["junc_per_km"], BRANCH_PERCENTILE))
    df["sig_branch"] = np.clip(df["junc_per_km"] / max(d_b, 1e-9), 0.0, 1.0)
    return df.assign(alpha=df["alpha_raw"])


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--raw-root", type=pathlib.Path, default=rsp.DEFAULT_RAW_FALLBACK)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--max-days", type=int, default=None)
    cli = ap.parse_args()
    cli.out.mkdir(parents=True, exist_ok=True)

    sys.argv = ["substrate_signatures"]
    args = rsp.parse_args()
    args.frames_source = "raw"
    args.min_links = MIN_LINKS_LIFE
    graph, v_ff = rsp.load_graph_vff()
    x, y, _, _ = rsp.projected_xy(graph)
    reliable = np.where(np.isfinite(v_ff) & (v_ff > 0))[0].astype(np.int32)
    tree = cKDTree(np.column_stack([x[reliable], y[reliable]]))
    all_tree = cKDTree(np.column_stack([x, y]))
    neighbours = rsp.build_link_neighbors(graph)
    th = link_bearings(graph)

    days = sorted(
        p.name
        for p in cli.raw_root.iterdir()
        if p.is_dir() and not p.name.startswith("_")
    )[: cli.max_days]
    footprint, onset = [], []
    for i, day in enumerate(days, 1):
        episodes, _, _ = rsp.reconstruct_episodes(
            [day], graph, v_ff, cli.raw_root, args, tree, reliable, neighbours, x, y
        )
        for ep in episodes:
            row = footprint_row(
                ep, day, args.buffer_km, graph, th, x, y, tree, reliable, neighbours
            )
            if row is None:
                continue
            footprint.append(row)
            disc = onset_row(ep, day, graph, th, x, y, all_tree)
            if disc is not None:
                onset.append(disc)
        print(f"[{i}/{len(days)}] {day}: {len(footprint)} events", flush=True)

    finish_footprint_table(footprint).to_csv(
        cli.out / "event_substrate_signatures.csv", index=False
    )
    pd.DataFrame(onset).to_csv(cli.out / "onset_window_signatures.csv", index=False)
    print(f"wrote {len(footprint)} events to {cli.out}")


if __name__ == "__main__":
    main()
