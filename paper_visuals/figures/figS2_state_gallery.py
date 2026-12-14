"""Supplementary Fig. 2 state gallery: real CLE frames per adopted state.

For every state, reconstruct the days that contain the most frames of that
state, compute per-frame dynamic features on the reconstructed episodes,
normalize with the stored bounds, and draw the N frames closest to the
state centroid. Grey = the event's fixed local substrate, red = the actually
congested links at that frame. This bypasses event-id bookkeeping: the drawn
frame is, by construction, the best real exemplar of the state.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree

matplotlib.use("Agg")

PROJECT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "pipeline/state"))
import run_state_pipeline as rsp  # noqa: E402
import six_descriptors  # noqa: E402

import os as _os
STATE = pathlib.Path(_os.environ.get("CLE_STATE_OUT",
                     _os.environ.get("PAPER_VISUALS_STATE_DIR", PROJECT / "data")))
OUT = pathlib.Path(_os.environ.get("PAPER_VISUALS_OUTPUT_DIR", PROJECT / "generated")) / "figS2"
# Names are read from the state layer actually being drawn; a hardcoded
# fallback silently mislabels the gallery whenever the layer is refit, which
# is how three figures in this project once carried a stale alphabet.
NAME: dict[str, str] = {}




def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-state", type=int, default=3)
    ap.add_argument("--days-per-state", type=int, default=4)
    ap.add_argument("--window-km", type=float, default=4.0,
                    help="Side length of the common geographic window for every panel.")
    ap.add_argument("--out", type=pathlib.Path, default=OUT / "fig2b_state_gallery.png")
    ap.add_argument("--frame-table", type=pathlib.Path,
                    default=STATE / "frame_state_table.csv.gz",
                    help="Full-corpus frame table; the bundled five-event subset is insufficient.")
    ap.add_argument("--check-inputs", action="store_true",
                    help="Check state catalog, normalization bounds and frame-table columns without reconstructing maps.")
    cli = ap.parse_args()

    bounds = json.loads((STATE / "state_pipeline_summary.json").read_text())["normalization_bounds"]
    cat = pd.read_csv(STATE / "state_catalog.csv").sort_values("state_index")
    if "state_tag" not in cat.columns:
        raise SystemExit(f"{STATE}/state_catalog.csv carries no state_tag "
                         "column; the gallery will not guess state names.")
    NAME.update({r.state: str(r.state_tag).replace("_", " ")
                 for r in cat.itertuples()})
    states = [s for s in cat["state"] if s != "S0"]
    norm_cols = [f"{f}_norm" for f in six_descriptors.DESC]
    centroid = cat.set_index("state")[norm_cols]

    columns = pd.read_csv(cli.frame_table, nrows=0).columns
    missing = {"day", "state", "A"} - set(columns)
    if missing:
        raise SystemExit("Full-corpus frame table required; missing columns: "
                         + ", ".join(sorted(missing))
                         + ". The bundled five-event plotting subset cannot select gallery days.")
    for feature in six_descriptors.DESC:
        values = np.asarray(bounds[feature], dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all() or values[1] <= values[0]:
            raise SystemExit(f"Invalid normalization bounds: {feature}")
    if cli.check_inputs:
        print(f"state catalog: {len(states)} congested states; six normalization bounds: OK")
        print("full frame-table column schema: OK; raw/map reconstruction was not run")
        return

    # which days to reconstruct per state (most frames of that state)
    ft = pd.read_csv(cli.frame_table, usecols=["day", "state", "A"])
    ft = ft[ft["A"] > 0]
    day_rank = {s: (ft[ft["state"] == s]["day"].value_counts()
                    .head(cli.days_per_state).index.tolist()) for s in states}
    need_days = sorted({d for ds in day_rank.values() for d in ds})
    print(f"reconstructing {len(need_days)} days", flush=True)

    sys.argv = ["make_state_gallery"]
    args = rsp.parse_args()
    args.frames_source = "raw"
    args.min_links = 10
    graph, v_ff = rsp.load_graph_vff()
    x, y, _, _ = rsp.projected_xy(graph)
    ridx = np.where(np.isfinite(v_ff) & (v_ff > 0))[0].astype(np.int32)
    tree = cKDTree(np.column_stack([x[ridx], y[ridx]]))
    neigh = rsp.build_link_neighbors(graph)
    length = np.asarray(graph["length_km"], dtype=float)

    lo = np.array([bounds[f][0] for f in six_descriptors.DESC])
    hi = np.array([bounds[f][1] for f in six_descriptors.DESC])

    def norm_vec(feat: dict) -> np.ndarray:
        raw = np.array([feat[f] for f in six_descriptors.DESC])
        return np.clip((raw - lo) / np.maximum(hi - lo, 1e-9), 0, 1)

    # candidate frames: (state) -> list of (dist, links, substrate, feat)
    cand: dict[str, list] = {s: [] for s in states}
    day_cache: dict[str, list] = {}
    for day in need_days:
        eps, _, _ = rsp.reconstruct_episodes([day], graph, v_ff, rsp.DEFAULT_RAW_FALLBACK,
                                             args, tree, ridx, neigh, x, y)
        subs = {ep.event_id: rsp.substrate_for_footprint(ep.footprint_links, args.buffer_km,
                                                         tree, ridx, neigh, x, y) for ep in eps}
        rows = []
        for ep in eps:
            sub_len = float(length[subs[ep.event_id]].sum())
            for t, links in ep.by_t.items():
                links = np.asarray(links, dtype=np.int32)
                if len(links) < 4:
                    continue
                feat = six_descriptors.six_descriptors(links, ep.ratios_by_t.get(t, {}), sub_len, graph, x, y)
                cx = float(np.mean(x[links])); cy = float(np.mean(y[links]))
                rows.append((norm_vec(feat), links, subs[ep.event_id], feat,
                             ep.event_id, cx, cy))
        day_cache[day] = rows
        print(f"  {day}: {len(rows)} candidate frames", flush=True)

    MIN_SEP_KM = 3.0   # exemplars of one state must come from places this far apart
    for s in states:
        target = centroid.loc[s].to_numpy(float)
        med_size = float(cat.set_index("state").loc[s, "size"])
        pool = []
        for day in day_rank[s]:
            for nv, links, sub, feat, ev, cx, cy in day_cache.get(day, []):
                pool.append((float(np.linalg.norm(nv - target)), links, sub,
                             feat, ev, cx, cy))
        pool.sort(key=lambda r: r[0])
        # Closest to the centroid, but never twice from the same event and
        # never twice from the same part of the city, so the three panels
        # show the state on three different local networks. Frames below the
        # state's median size are skipped while alternatives remain: the
        # panel exists to make the morphology visible, and the sub-median
        # frames of a state can be too small to read at the common scale.
        def select(require_size: bool) -> list:
            picked, evs, locs = [], set(), []
            for dist, links, sub, feat, ev, cx, cy in pool:
                if ev in evs:
                    continue
                if require_size and feat["size"] < med_size:
                    continue
                if any((cx - px) ** 2 + (cy - py) ** 2 < MIN_SEP_KM ** 2
                       for px, py in locs):
                    continue
                picked.append((dist, links, sub, feat))
                evs.add(ev); locs.append((cx, cy))
                if len(picked) >= cli.per_state:
                    break
            return picked
        picked = select(require_size=True)
        if len(picked) < cli.per_state:
            picked = select(require_size=False)
        cand[s] = picked

    # --- draw gallery: rows = states, cols = per_state examples ------------
    # every panel is drawn at the SAME geographic scale (fixed km window) so
    # differences in apparent size/fragmentation are real, not zoom artifacts.
    lat_ref = float(np.nanmean(np.asarray(graph["mid_lat"], dtype=float)))
    deg_per_km_lat = 1.0 / 111.32
    deg_per_km_lon = 1.0 / (111.32 * np.cos(np.radians(lat_ref)))
    half = cli.window_km / 2.0
    nrow, ncol = len(states), cli.per_state
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.9 * nrow), dpi=200)
    axes = np.atleast_2d(axes)
    segs = graph["segments"]
    for r, s in enumerate(states):
        for c in range(ncol):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(cand[s]):
                continue
            dist, links, sub, feat = cand[s][c]
            ax.add_collection(LineCollection(segs[sub], colors="#cbd5e1", linewidths=0.6,
                                             alpha=0.8, zorder=1))
            ax.add_collection(LineCollection(segs[links], colors="#dc2626", linewidths=2.0, zorder=3))
            # centre the fixed window on the congested links
            cl = segs[links]
            cx = float(cl[:, :, 0].mean())
            cy = float(cl[:, :, 1].mean())
            ax.set_xlim(cx - half * deg_per_km_lon, cx + half * deg_per_km_lon)
            ax.set_ylim(cy - half * deg_per_km_lat, cy + half * deg_per_km_lat)
            ax.set_aspect("equal")
            if c == 0:
                ax.set_title(f"{s}  {NAME[s]}", fontsize=9.5,
                             fontweight="bold", loc="left")
    # scale bar INSIDE the top-right panel, anchored in axes fractions
    ax = axes[0, -1]
    x1, y1 = ax.get_xlim()[1], ax.get_ylim()[1]
    bar_x0 = x1 - 1.35 * deg_per_km_lon
    bar_y = y1 - 0.30 * deg_per_km_lat
    ax.plot([bar_x0, bar_x0 + deg_per_km_lon], [bar_y, bar_y],
            color="#111827", lw=2, solid_capstyle="butt")
    ax.text(bar_x0 + 0.5 * deg_per_km_lon, bar_y + 0.08 * deg_per_km_lat,
            "1 km", ha="center", va="bottom", fontsize=6.6)
    fig.tight_layout()
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(cli.out, bbox_inches="tight", facecolor="white")
    fig.savefig(cli.out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("written", cli.out)


if __name__ == "__main__":
    main()
