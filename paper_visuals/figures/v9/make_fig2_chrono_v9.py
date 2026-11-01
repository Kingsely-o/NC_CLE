"""v9 (2026-10-27): legend phase label 'Growth (formation)' -> 'Formation'; card titles 'Linear corridor' -> 'Corridor' and 'Gridiron' -> 'Gridded' (second round, same day); output to figures/v9/cards

Copied from v8/make_fig2_chrono_v8.py; only the edits listed above differ.

Fig 2 cards b-f, chronological redesign (2026-08-19, author-directed).

The previous card put ONE panel per distinct state and drew the event's
trajectory as a transition graph underneath; the positional alignment
suggested a one-to-one reading that the arcs then broke, and the first
congested state carried two captions (onset and its state name).

This redesign tells each life cycle the way panel a does, strictly in
time order: uncongested, then one panel per RUN of the event's
run-compressed active trajectory (snapshot = the run's most developed
frame), then recovered. The chain below has one node per panel and only
straight arrows between neighbours, solid while the event is growing and
dashed red while it recovers, so panels and chain correspond exactly and
every panel carries exactly one name. Revisited states simply appear
again, which is the honest picture. All arrowheads share one size.

Panels are drawn as vectors straight from the day reconstruction (about
one minute per day, five days). Output: figures/v8/cards/<class>_card.png,
then assemble with make_fig2_montage_v8.py.
"""
from __future__ import annotations

import importlib.util
import argparse
import itertools
import json
import os
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica",
                                          "DejaVu Sans"]
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402
from matplotlib.gridspec import GridSpec           # noqa: E402
from matplotlib.patches import (FancyArrowPatch,   # noqa: E402
                                FancyBboxPatch)

PROJECT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "cand", PROJECT / "figures/v6/make_fig1_candidates.py")
cand = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cand)
sys.path.insert(0, str(PROJECT / "pipeline/state"))
import run_state_pipeline as rsp  # noqa: E402

STATE = pathlib.Path(os.environ.get("PAPER_VISUALS_STATE_DIR", PROJECT / "data"))
OUT = pathlib.Path(os.environ.get("PAPER_VISUALS_OUTPUT_DIR", PROJECT / "generated")) / "v9/cards"


def _names_from_catalog(state_dir, wrap: bool):
    """State names read from the layer actually being drawn.

    The tags are assigned per corpus by v5.tag_states, so a hardcoded
    dictionary silently mislabels a figure whenever the state layer is
    refit. Reading the catalog keeps the caption honest by construction.
    """
    import pandas as _pd
    cat = _pd.read_csv(pathlib.Path(state_dir) / "state_catalog.csv")
    out = {}
    for r in cat.itertuples():
        tag = str(r.state_tag)
        if r.state == "S0":
            out[r.state] = "uncongested"
            continue
        words = tag.split("_")
        if wrap and len(words) > 1:
            out[r.state] = words[0] + "\n" + " ".join(words[1:])
        else:
            out[r.state] = " ".join(words)
    return out


CARDS = [
    # 2026-06-08_00096 was the 72-day pick; on 103 days its substrate
    # reclassifies to mixed_chaotic (one of the 0.4% of shared events that
    # flip), so the card would show a non-corridor event. Re-picked by the
    # same rule on the 103-day corpus: visited set == {S3, S4}, excess 0,
    # highest peak_A among candidates from a complete day.
    ("linear_corridor", "b", "Corridor", "2026-06-05_00040", "#e07b39"),
    ("radial", "c", "Radial", "2026-06-17_00070", "#3b6bb5"),
    ("grid_like", "d", "Gridded", "2026-05-09_00048", "#3d8b4f"),
    ("organic", "e", "Organic", "2026-05-06_00009", "#2a8a8c"),
    ("mixed_chaotic", "f", "Mixed", "2026-04-30_00105", "#7b5cb8"),
]
CARD_W_IN = 81 / 25.4
NAME: dict[str, str] = {}   # filled from the state catalog in main()
DARK = "#1f2937"
REC = "#d1495b"
GROWTH_PHASES = {"onset", "growth", "peak_plateau"}
HEAD_MS = 6.0          # one arrowhead size everywhere
# vector panel line weights at the final printed size
GREY_LW, RED_LW = 0.35, 1.15


def tint(hex_color: str, f: float = 0.82) -> tuple:
    rgb = matplotlib.colors.to_rgb(hex_color)
    return tuple(c + (1.0 - c) * f for c in rgb)


def chrono_stages(ev_rows: pd.DataFrame) -> list[dict]:
    """S0 head, one stage per active run in time order, S0 tail.

    Each run's snapshot is its most developed frame; a run is a growth or
    a recovery step by the lifecycle phase of its first frame, the same
    rule as the published edge list."""
    ev_rows = ev_rows.sort_values("frame_index")
    act = ev_rows[ev_rows["A"] > 0]
    anch = ev_rows[ev_rows["is_anchor_zero"]]
    rows = list(zip(act["state"], act["phase"], act["frame_index"],
                    act["A"]))
    stages = [{"kind": "before", "state": "S0",
               "t": int(anch["frame_index"].min()) if len(anch) else None,
               "growth": True}]
    for st, grp in itertools.groupby(rows, key=lambda r: r[0]):
        grp = list(grp)
        best = max(grp, key=lambda r: r[3])
        stages.append({"kind": "run", "state": st, "t": int(best[2]),
                       "growth": grp[0][1] in GROWTH_PHASES})
    stages.append({"kind": "after", "state": "S0",
                   "t": int(anch["frame_index"].max()) if len(anch) else None,
                   "growth": False})
    return stages


def render_card(cls, letter, title, ev, accent, stages, ep, segs, sub,
                xlim, ylim):
    n = len(stages)
    fig = plt.figure(figsize=(CARD_W_IN, CARD_W_IN * 9 / 16), dpi=600)
    gs = GridSpec(2, n, height_ratios=[1.25, 1.0], hspace=0.52,
                  wspace=0.08, left=0.035, right=0.965, top=0.80,
                  bottom=0.05, figure=fig)

    # ------------------------------------------------- snapshot panels
    for i, sg in enumerate(stages):
        ax = fig.add_subplot(gs[0, i])
        t = sg["t"]
        red = (np.asarray(ep.by_t.get(int(t), []), dtype=np.int32)
               if t is not None else np.array([], dtype=np.int32))
        cand.draw_panel(ax, segs, sub, red, xlim, ylim,
                        grey_lw=GREY_LW, red_lw=RED_LW)
        for sp in ("left", "right", "top", "bottom"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_edgecolor("#c8cdd4")
            ax.spines[sp].set_linewidth(0.4)
        ax.set_title(sg["state"], fontsize=7.0, fontweight="bold",
                     color=DARK, pad=4)
        if sg["kind"] == "before":
            cap = "uncongested"
        elif sg["kind"] == "after":
            cap = "recovered"
        else:
            cap = NAME[sg["state"]]
        ax.text(0.5, -0.10, cap, transform=ax.transAxes, ha="center",
                va="top", fontsize=4.8, color="#4b5563")

    # -------------------------- chain: one node per panel, time order
    axc = fig.add_subplot(gs[1, :])
    axc.axis("off")
    axc.set_xlim(0, n)
    axc.set_ylim(-1.45, 0.95)
    y0 = 0.30
    node_x = [i + 0.5 for i in range(n)]
    ppx_chain = (CARD_W_IN * 0.93 * 72) / n

    for i in range(n - 1):
        # the step into stage i+1 belongs to that stage's phase
        solid = stages[i + 1]["growth"]
        axc.add_patch(FancyArrowPatch(
            (node_x[i], y0), (node_x[i + 1], y0), arrowstyle="-",
            lw=1.0 if solid else 0.9,
            color=DARK if solid else REC, ls="-" if solid else "--",
            shrinkA=7, shrinkB=7, zorder=2))
        axc.scatter([node_x[i + 1] - (7.0 + HEAD_MS / 2) / ppx_chain],
                    [y0], marker=(3, 0, -90), s=HEAD_MS ** 2,
                    color=DARK if solid else REC, zorder=2)

    for i, sg in enumerate(stages):
        axc.scatter([node_x[i]], [y0], s=210, facecolor=tint(accent),
                    edgecolor=accent, linewidth=1.0, zorder=3)
        axc.text(node_x[i], y0, sg["state"], ha="center", va="center",
                 fontsize=7.0, fontweight="bold", color=DARK, zorder=4)

    # legend
    ly = -1.22
    axc.plot([0.25, 0.75], [ly, ly], color=DARK, lw=1.0)
    axc.plot([0.75], [ly], marker=(3, 0, -90), ms=4, color=DARK)
    axc.text(0.88, ly, "Formation", fontsize=5.6, va="center",
             color=DARK)
    x1 = 0.25 + 0.38 * n
    axc.plot([x1, x1 + 0.5], [ly, ly], color=REC, lw=0.9, ls="--")
    axc.plot([x1 + 0.5], [ly], marker=(3, 0, -90), ms=4, color=REC)
    axc.text(x1 + 0.63, ly, "Recovery", fontsize=5.6, va="center",
             color=REC)

    fig.text(0.022, 0.962, letter, fontsize=11, fontweight="bold",
             color="#111827", va="top")
    fig.text(0.055, 0.955, title, fontsize=9.5, fontweight="bold",
             color=accent, va="top")
    fig.add_artist(FancyBboxPatch(
        (0.006, 0.010), 0.988, 0.978,
        boxstyle="round,pad=0.002,rounding_size=0.012",
        transform=fig.transFigure, fill=False, edgecolor=accent,
        linewidth=1.3))

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{cls}_card.png", facecolor="white")
    plt.close(fig)
    print(f"{cls}: card done ({n} panels: "
          + " -> ".join(s['state'] for s in stages) + ")", flush=True)


def main(sequences_only: bool = False):
    NAME.update(_names_from_catalog(STATE, wrap=True))
    ft = pd.read_csv(STATE / "frame_state_table.csv.gz",
                     usecols=["event_id", "frame_index", "state", "A",
                              "phase", "is_anchor_zero",
                              "dominant_substrate_type"])
    if sequences_only:
        sequences = {}
        for cls, letter, title, ev, accent in CARDS:
            rows = ft[ft["event_id"] == ev]
            if rows.empty:
                raise ValueError(f"missing exemplar frames: {ev}")
            stages = chrono_stages(rows)
            sequences[cls] = {"event_id": ev, "stages": stages}
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / "exemplar_sequences.json"
        path.write_text(json.dumps(sequences, indent=2) + "\n", encoding="utf-8")
        print(f"sequences only (no raw reconstruction) -> {path}", flush=True)
        return
    ctx = cand.load_graph()
    args, graph, v_ff, x, y, ridx, tree, neigh = ctx
    segs = graph["segments"]

    by_day: dict[str, list] = {}
    for cls, letter, title, ev, accent in CARDS:
        by_day.setdefault(ev.split("_")[0], []).append(
            (cls, letter, title, ev, accent))

    for day in sorted(by_day):
        eps, _, _ = rsp.reconstruct_episodes(
            [day], graph, v_ff, rsp.DEFAULT_RAW_FALLBACK, args, tree, ridx,
            neigh, x, y)
        eps_by_id = {ep.event_id: ep for ep in eps}
        for cls, letter, title, ev, accent in by_day[day]:
            ep = eps_by_id[ev]
            sub = rsp.substrate_for_footprint(ep.footprint_links,
                                              args.buffer_km, tree, ridx,
                                              neigh, x, y)
            ss = segs[sub]
            cx0, cx1 = ss[:, :, 0].min(), ss[:, :, 0].max()
            cy0, cy1 = ss[:, :, 1].min(), ss[:, :, 1].max()
            mx = 0.06 * (cx1 - cx0 + 1e-6)
            my = 0.06 * (cy1 - cy0 + 1e-6)
            stages = chrono_stages(ft[ft["event_id"] == ev])
            render_card(cls, letter, title, ev, accent, stages, ep, segs,
                        sub, (cx0 - mx, cx1 + mx), (cy0 - my, cy1 + my))
    print(f"cards -> {OUT}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences-only", action="store_true",
                        help="export the five event sequences without raw reconstruction")
    args = parser.parse_args()
    main(sequences_only=args.sequences_only)
