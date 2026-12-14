"""Size of the cycles counted by the loopiness descriptor (Supplementary Note 3).

Loopiness is log(1 + beta_1) with beta_1 = |E| - |V| + c on the road
multigraph, so two carriageways between the same pair of nodes count as a
cycle although they enclose no area. For every active frame of a sample of
days this script separates the two cases:

  b1_multi   the descriptor's count, parallel edges included
  b1_simple  the same count with parallel edges collapsed: cycles that
             enclose ground
  ring       the 2-core of the simple congested subgraph (the segments that
             carry those cycles), with its length and the longer side of its
             bounding box

The Supplementary Note 3 statements (median cycle extent of 14 m; about half
of the looped S2 frames close cycles only through paired carriageways) are
`ring_bbox_km_median` and 1 - `frac_of_looped_that_are_real` for S2.

Frames are joined to the published state table by (event_id, frame_index),
so no state is re-derived. Events are reconstructed from the raw speed-band
snapshots; needs LTA_CLE_ROOT, LTA_TRAFFIC_SPEED_BANDS and
SINGAPORE_DATA_ROOT (state/frame_state_table.csv.gz), none distributed.

    python paper_visuals/pipeline/state/ring_geometry.py --out ring_geometry.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PROJECT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "pipeline/state"))
import run_state_pipeline as rsp  # noqa: E402

N_DAYS = 12
MIN_LINKS_LIFE = 10
MIN_FRAME_LINKS = 4


def simple_adjacency(links, start_node, end_node):
    """Undirected simple graph of a congested link set.

    Returns (adjacency, edge_to_link). Self loops and repeated node pairs
    collapse, which is the point: the multigraph count credits both.
    """
    adj: dict[int, set[int]] = collections.defaultdict(set)
    edge_to_link: dict[frozenset, int] = {}
    for link in links:
        u, v = int(start_node[link]), int(end_node[link])
        if u == v:
            continue
        adj[u].add(v)
        adj[v].add(u)
        edge_to_link.setdefault(frozenset((u, v)), int(link))
    return adj, edge_to_link


def nodes_and_components(links, start_node, end_node):
    """Node set and component count of the congested multigraph, built as the
    loopiness descriptor builds them."""
    nodes = set()
    for link in links:
        nodes.add(int(start_node[link]))
        nodes.add(int(end_node[link]))
    parent = {n: n for n in nodes}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for link in links:
        a, b = find(int(start_node[link])), find(int(end_node[link]))
        if a != b:
            parent[a] = b
    return nodes, len({find(n) for n in nodes})


def two_core(adj, edge_to_link) -> list[int]:
    """Segments left after repeatedly peeling nodes of degree one: the part
    of the congested subgraph that lies on a cycle."""
    adj = {node: set(nbs) for node, nbs in adj.items()}
    edge_to_link = dict(edge_to_link)
    peeled = True
    while peeled:
        peeled = False
        for node in [n for n in list(adj) if len(adj[n]) <= 1]:
            for nb in list(adj[node]):
                adj[nb].discard(node)
                edge_to_link.pop(frozenset((node, nb)), None)
            del adj[node]
            peeled = True
    return list(edge_to_link.values())


def frame_cycles(links: np.ndarray, start_node, end_node, length, x, y) -> tuple | None:
    """(b1_multi, b1_simple, ring length, ring bounding-box side, frame length)."""
    nodes, n_comp = nodes_and_components(links, start_node, end_node)
    if not nodes:
        return None
    b1_multi = max(int(len(links)) - len(nodes) + n_comp, 0)
    adj, edge_to_link = simple_adjacency(links, start_node, end_node)
    b1_simple = max(len(edge_to_link) - len(nodes) + n_comp, 0)
    ring = two_core(adj, edge_to_link)
    if ring:
        ring_len = float(length[ring].sum())
        bbox = max(float(np.ptp(x[ring])), float(np.ptp(y[ring])))
    else:
        ring_len, bbox = 0.0, 0.0
    return int(b1_multi), int(b1_simple), ring_len, bbox, float(length[links].sum())


def summarise(grp: pd.DataFrame) -> dict:
    looped = grp[grp["b1_multi"] > 0]
    real = grp[grp["b1_simple"] > 0]
    entry = {
        "n_frames": int(len(grp)),
        "frac_b1_multi_positive": float((grp["b1_multi"] > 0).mean()),
        "frac_b1_simple_positive": float((grp["b1_simple"] > 0).mean()),
        "frac_of_looped_that_are_real": (
            float((looped["b1_simple"] > 0).mean()) if len(looped) else None
        ),
        "b1_multi_mean": float(grp["b1_multi"].mean()),
        "b1_simple_mean": float(grp["b1_simple"].mean()),
    }
    if len(real):
        entry.update(
            {
                "ring_len_km_median": float(real["ring_len_km"].median()),
                "ring_len_km_p90": float(real["ring_len_km"].quantile(0.9)),
                "ring_len_km_max": float(real["ring_len_km"].max()),
                "ring_bbox_km_median": float(real["ring_bbox_km"].median()),
                "ring_bbox_km_p90": float(real["ring_bbox_km"].quantile(0.9)),
                "frac_bbox_under_0.1km": float((real["ring_bbox_km"] < 0.1).mean()),
                "frac_bbox_under_0.3km": float((real["ring_bbox_km"] < 0.3).mean()),
                "ring_share_of_frame_length_median": float(
                    (real["ring_len_km"] / real["frame_len_km"]).median()
                ),
            }
        )
    return entry


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--days",
        type=int,
        default=N_DAYS,
        help="number of days, spread evenly across the corpus",
    )
    ap.add_argument("--raw-root", type=pathlib.Path, default=rsp.DEFAULT_RAW_FALLBACK)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    cli = ap.parse_args()

    data_root = os.environ.get("SINGAPORE_DATA_ROOT")
    if not data_root:
        raise SystemExit(
            "set SINGAPORE_DATA_ROOT to the folder holding state/frame_state_table.csv.gz"
        )
    table = pd.read_csv(
        pathlib.Path(data_root) / "state/frame_state_table.csv.gz",
        usecols=["event_id", "day", "frame_index", "state", "A"],
    )
    table = table[table["A"] > 0]
    all_days = sorted(table["day"].unique())
    picks = np.linspace(0, len(all_days) - 1, cli.days).round().astype(int)
    days = sorted({all_days[i] for i in picks})
    state_of = {
        (r.event_id, r.frame_index): r.state
        for r in table[table["day"].isin(days)].itertuples()
    }

    sys.argv = ["ring_geometry"]
    args = rsp.parse_args()
    args.frames_source = "raw"
    args.min_links = MIN_LINKS_LIFE
    graph, v_ff = rsp.load_graph_vff()
    x, y, _, _ = rsp.projected_xy(graph)  # kilometres
    reliable = np.where(np.isfinite(v_ff) & (v_ff > 0))[0].astype(np.int32)
    tree = cKDTree(np.column_stack([x[reliable], y[reliable]]))
    neighbours = rsp.build_link_neighbors(graph)
    length = np.asarray(graph["length_km"], dtype=float)
    start_node, end_node = (
        np.asarray(graph["start_node"]),
        np.asarray(graph["end_node"]),
    )

    rows = []
    for day in days:
        episodes, _, _ = rsp.reconstruct_episodes(
            [day], graph, v_ff, cli.raw_root, args, tree, reliable, neighbours, x, y
        )
        for ep in episodes:
            for t, links in ep.by_t.items():
                state = state_of.get((ep.event_id, int(t)))
                links = np.asarray(links, dtype=np.int32)
                if state is None or len(links) < MIN_FRAME_LINKS:
                    continue
                cycles = frame_cycles(links, start_node, end_node, length, x, y)
                if cycles is not None:
                    rows.append((state, *cycles))
        print(f"{day}: {len(rows)} frames so far", flush=True)

    df = pd.DataFrame(
        rows,
        columns=[
            "state",
            "b1_multi",
            "b1_simple",
            "ring_len_km",
            "ring_bbox_km",
            "frame_len_km",
        ],
    )
    out = {
        "days": days,
        "n_frames": int(len(df)),
        "by_state": {s: summarise(g) for s, g in df.groupby("state")},
    }
    cli.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {cli.out}")


if __name__ == "__main__":
    main()
