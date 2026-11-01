"""Sixth Fig 1 card (16:9, same pixel size as the class cards): the anatomy
of ONE congestion life cycle.

Top: six footprint snapshots evenly spaced over the event's active window
(the state at that frame above each panel, roman numeral for cross
reference). Bottom: the numeric life cycle, time of day on x, congested
length in km on y, one point per 5-minute frame coloured by state
(sequential palette ordered by state extent), dotted verticals anchoring
the six snapshots to the curve. The event is the organic story CLE, which
visits the alphabet from thread to extensive and back.
"""
from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica",
                                          "DejaVu Sans"]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

PROJECT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "cand", PROJECT / "figures/v6/make_fig1_candidates.py")
cand = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cand)
sys.path.insert(0, str(PROJECT / "pipeline/state"))
import run_state_pipeline as rsp  # noqa: E402

STATE = pathlib.Path(os.environ.get("PAPER_VISUALS_STATE_DIR", PROJECT / "data"))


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

OUT = pathlib.Path(os.environ.get("PAPER_VISUALS_OUTPUT_DIR", PROJECT / "generated")) / "v9/cards"

CARD_W_IN = 81 / 25.4        # half the 162 mm text width
EVENT = "2026-05-06_00009"
TITLE = "Anatomy of one congestion life cycle"
ACCENT = "#334155"
N_SNAPS = 6
DARK = "#1f2937"
ROMAN = ["i", "ii", "iii", "iv", "v", "vi"]
# sequential palette ordered by state extent; S0 grey
SCOL = {"S0": "#9ca3af",
        # one clearly separated hue per state (Okabe-Ito based); the viridis
        # samples used before put S2/S3/S4 on neighbouring greens that could
        # not be told apart in the timeline dots
        "S1": "#0072b2",   # blue
        "S2": "#e69f00",   # orange
        "S3": "#009e73",   # green
        "S4": "#cc79a7",   # magenta
        "S5": "#4b2e83"}   # deep violet
SNAME: dict[str, str] = {}   # filled from the state catalog in main()


def main():
    SNAME.update(_names_from_catalog(STATE, wrap=False))
    ft = pd.read_csv(STATE / "frame_state_table.csv.gz",
                     usecols=["event_id", "frame_index", "state", "A",
                              "size", "is_anchor_zero"])
    ev = ft[ft["event_id"] == EVENT].sort_values("frame_index")
    act = ev[ev["A"] > 0]
    t0, t1 = int(act["frame_index"].min()), int(act["frame_index"].max())
    ev = ev[(ev["frame_index"] >= t0 - 3) & (ev["frame_index"] <= t1 + 3)]

    # snapshots that walk the arc: onset, one frame per state on the way
    # up (most developed), the overall peak, and the last frame
    peak_t = int(act.loc[act["A"].idxmax(), "frame_index"])
    st_at = dict(zip(act["frame_index"].astype(int), act["state"]))
    picks = {t0, t1, peak_t}
    for st, grp in act.groupby("state", sort=False):
        r = int(grp.loc[grp["A"].idxmax(), "frame_index"])
        dup_start = abs(r - t0) <= 2 and st == st_at[t0]
        dup_end = abs(r - t1) <= 2 and st == st_at[t1]
        if not (dup_start or dup_end):
            picks.add(r)
    snap_ts = sorted(picks)
    while len(snap_ts) > N_SNAPS:      # drop the least-spaced interior pick
        gaps = [(snap_ts[i + 1] - snap_ts[i - 1], i)
                for i in range(1, len(snap_ts) - 1)]
        snap_ts.pop(min(gaps)[1])
    frames_avail = sorted(int(t) for t in act["frame_index"])
    while len(snap_ts) < N_SNAPS:      # fill the widest gap
        gaps = [(snap_ts[i + 1] - snap_ts[i], i)
                for i in range(len(snap_ts) - 1)]
        g, i = max(gaps)
        mid = snap_ts[i] + g // 2
        t = min(frames_avail, key=lambda f: abs(f - mid))
        if t in snap_ts:
            break
        snap_ts.append(t)
        snap_ts.sort()

    # reconstruct the day for the footprints
    ctx = cand.load_graph()
    args, graph, v_ff, x, y, ridx, tree, neigh = ctx
    day = EVENT.split("_")[0]
    eps, _, _ = rsp.reconstruct_episodes([day], graph, v_ff,
                                         rsp.DEFAULT_RAW_FALLBACK, args,
                                         tree, ridx, neigh, x, y)
    ep = next(e for e in eps if e.event_id == EVENT)
    sub = rsp.substrate_for_footprint(ep.footprint_links, args.buffer_km,
                                      tree, ridx, neigh, x, y)
    segs = graph["segments"]
    ss = segs[sub]
    cx0, cx1 = ss[:, :, 0].min(), ss[:, :, 0].max()
    cy0, cy1 = ss[:, :, 1].min(), ss[:, :, 1].max()
    mx = 0.06 * (cx1 - cx0 + 1e-6)
    my = 0.06 * (cy1 - cy0 + 1e-6)
    xlim, ylim = (cx0 - mx, cx1 + mx), (cy0 - my, cy1 + my)

    fig = plt.figure(figsize=(CARD_W_IN, CARD_W_IN * 9 / 16),
                     dpi=600)
    gs = GridSpec(2, N_SNAPS, height_ratios=[1.15, 1.0], hspace=0.32,
                  wspace=0.08, left=0.125, right=0.975, top=0.80,
                  bottom=0.135, figure=fig)

    state_at = dict(zip(ev["frame_index"].astype(int), ev["state"]))
    for i, t in enumerate(snap_ts):
        ax = fig.add_subplot(gs[0, i])
        red = np.asarray(ep.by_t.get(t, []), dtype=np.int32)
        # drawn at final size, so these are the printed weights
        cand.draw_panel(ax, segs, sub, red, xlim, ylim,
                        grey_lw=0.45, red_lw=1.1)
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#c8cdd4")
            sp.set_linewidth(0.4)
        st = state_at.get(t, "S0")
        ax.set_title(f"{ROMAN[i]}   {st}", fontsize=7.0,
                     fontweight="bold", color=DARK, pad=4)

    # numeric life cycle: time of day vs congested length, points by state
    axc = fig.add_subplot(gs[1, :])
    tt = ev["frame_index"].to_numpy() * 5.0          # minutes of day
    ell = np.expm1(ev["size"].to_numpy())            # size = log(1 + km)
    axc.fill_between(tt, ell, 0, color="#e5e7eb", alpha=0.65, zorder=1)
    axc.plot(tt, ell, color="#b6bcc4", lw=0.7, zorder=2)
    for st in ["S0", "S1", "S2", "S3", "S4", "S5"]:
        m = (ev["state"] == st).to_numpy()
        if m.any():
            axc.scatter(tt[m], ell[m], s=7, color=SCOL[st], zorder=3,
                        label=st if st != "S0" else None,
                        edgecolor="white", linewidth=0.25)
    ymax = float(ell.max()) * 1.46
    span = (tt.max() - tt.min()) or 1.0
    prev_x, drop = None, False
    for i, t in enumerate(snap_ts):
        xpos = t * 5.0
        axc.axvline(xpos, color="#9ca3af", lw=0.5, ls=":", zorder=1)
        # two snapshots can fall a single frame apart; keep every label
        # on one level and dodge the crowded one sideways instead
        close = prev_x is not None and (xpos - prev_x) / span < 0.05
        axc.text(xpos + (0.016 * span if close else 0.0), ymax * 0.985,
                 ROMAN[i], ha="center", va="top", fontsize=6,
                 color="#6b7280")
        prev_x = xpos
    axc.set_ylim(0, ymax)
    axc.set_xlim(tt.min() - 5, tt.max() + 5)
    hours = np.arange(np.ceil(tt.min() / 30) * 30,
                      tt.max() + 1, 30)
    axc.set_xticks(hours,
                   [f"{int(h // 60):02d}:{int(h % 60):02d}" for h in hours],
                   fontsize=6)
    axc.tick_params(axis="y", labelsize=6)
    axc.set_xlabel("time of day", fontsize=6.5)
    axc.set_ylabel("congested length (km)", fontsize=6.5)
    axc.spines[["top", "right"]].set_visible(False)
    # legend ABOVE the axes, in the empty band under the snapshot row,
    # so the stage verticals cannot touch it
    axc.legend(loc="lower left", fontsize=6, frameon=False, ncols=4,
               bbox_to_anchor=(0.0, 1.01), handletextpad=0.15,
               columnspacing=0.8, borderaxespad=0.0)

    fig.text(0.022, 0.962, "a", fontsize=11, fontweight="bold",
             color="#111827", va="top")
    fig.text(0.055, 0.955, TITLE, fontsize=9.5, fontweight="bold",
             color=ACCENT, va="top")
    fig.add_artist(FancyBboxPatch(
        (0.006, 0.010), 0.988, 0.978,
        boxstyle="round,pad=0.002,rounding_size=0.012",
        transform=fig.transFigure, fill=False, edgecolor=ACCENT,
        linewidth=2.2))

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "anatomy_card.png", facecolor="white")
    plt.close(fig)
    print(f"anatomy card -> {OUT / 'anatomy_card.png'}", flush=True)


if __name__ == "__main__":
    main()
