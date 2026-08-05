"""Fig 4 (occupancy-height style): CLE state pathways per fabric class
across demand regimes, 5 rows x 4 columns (All | AM | PM | Weekend).

Each cell places every state at its share of the subset's frames (S0
included, so the free-flow anchor is visible), node area follows the share,
and the class's backbone is drawn through the nodes: solid dark curves for
the greedy most-likely-growth walk from S0 (floor 0.025), dashed red curves
for the recovery retrace back to S0. Cell headers carry the story numbers:
event count, median peak extent (km), and the per-step probability that a
recovery transition exits directly to S0. Tributary is excluded (5 events).
"""
from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica",
                                          "DejaVu Sans"]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cle import paths
from cle.config import FRAME_MINUTES

STATE = paths.STATE_DIR
OUT = paths.FIG_DIR
ALL6 = [f"S{i}" for i in range(6)]
STATES = ALL6[1:]
GROWTH_PHASES = {"onset", "growth", "peak_plateau"}
CLASSES = [
    ("linear_corridor", "Linear corridor", "#e07b39"),
    ("radial", "Radial", "#3b6bb5"),
    ("grid_like", "Gridiron", "#3d8b4f"),
    ("organic", "Organic", "#2a8a8c"),
    ("mixed_chaotic", "Mixed", "#7b5cb8"),
]
REGIMES = ["All", "AM", "PM", "Weekend"]
REGIME_TITLE = {"All": "all events", "AM": "AM peak", "PM": "PM peak",
                "Weekend": "weekend", "offpeak": "weekday off-peak"}
DARK = "#1f2937"
REC = "#d1495b"
FLOOR = 0.025
# Two separate floors. WALK_FLOOR is the occupancy a state needs to be
# eligible for the modal pathway at all. DRAW_FLOOR is the higher bar a
# state must clear to be drawn when it is NOT on the pathway: an isolated
# dot at 2% of active frames invites a reading the data cannot support,
# so such states are left off the panel entirely.
WALK_FLOOR = 0.02
DRAW_FLOOR = 0.05
TEXT_W_IN = 162 / 25.4      # manuscript text width


def event_regimes(ft: pd.DataFrame) -> pd.Series:
    act = ft[ft["A"] > 0]
    first = act.groupby("event_id").agg(t0=("frame_index", "min"),
                                        day=("day", "first"))
    dow = pd.to_datetime(first["day"]).dt.dayofweek
    hh = first["t0"] * FRAME_MINUTES / 60.0
    reg = pd.Series("offpeak", index=first.index)
    reg[(hh >= 6) & (hh < 10)] = "AM"
    reg[(hh >= 16.5) & (hh < 20.5)] = "PM"
    reg[dow >= 5] = "Weekend"
    return reg


def cell_data(ft_sub: pd.DataFrame):
    """Occupancy over ALL frames, transition rows over active frames,
    entry state, exit probability, median peak extent."""
    occ_all = ft_sub["state"].value_counts(normalize=True)
    act_c = ft_sub[ft_sub["A"] > 0]["state"].value_counts(normalize=True)
    # The five congested states are placed on the ACTIVE-frame base, the one
    # used everywhere else in the paper. S0 keeps its all-frame share for the
    # record but is drawn as a baseline anchor, off the occupancy scale.
    occ = {s: float(act_c.get(s, 0.0)) for s in STATES}
    occ["S0"] = float(occ_all.get("S0", 0.0))
    # transitions over the FULL frame sequence, so exits into S0 are seen
    seq = ft_sub.sort_values(["event_id", "frame_index"])
    act = ft_sub[ft_sub["A"] > 0].sort_values(["event_id", "frame_index"])

    same = seq["event_id"].to_numpy()[1:] == seq["event_id"].to_numpy()[:-1]
    consec = seq["frame_index"].to_numpy()[1:] == \
        seq["frame_index"].to_numpy()[:-1] + 1
    ok = same & consec
    frm = seq["state"].to_numpy()[:-1][ok]
    to = seq["state"].to_numpy()[1:][ok]
    ph = np.where(np.isin(seq["phase"].to_numpy()[:-1][ok],
                          list(GROWTH_PHASES)), "growth", "recovery")
    tp = pd.DataFrame({"frm": frm, "to": to, "ph": ph})
    prob: dict[tuple[str, str], dict[str, float]] = {}
    for (p, f), grp in tp.groupby(["ph", "frm"]):
        c = grp["to"].value_counts(normalize=True)
        prob[(p, f)] = {k: float(v) for k, v in c.items()}

    firsts = act.groupby("event_id")["state"].first()
    entry_state = firsts.mode().iloc[0]
    entry_pr = float((firsts == entry_state).mean())

    rec_from_c = tp[(tp["ph"] == "recovery") & tp["frm"].isin(STATES)]
    p_exit = float((rec_from_c["to"] == "S0").mean()) if len(rec_from_c) \
        else np.nan
    peak_km = float(ft_sub.groupby("event_id")["peak_cov_km"].first()
                    .median())
    n_ev = int(ft_sub["event_id"].nunique())
    return occ, prob, entry_state, entry_pr, p_exit, peak_km, n_ev


def backbone(occ, prob, entry_state, entry_pr):
    shown = [s for s in STATES if occ[s] >= WALK_FLOOR]

    def top(phase, cur, allowed):
        row = prob.get((phase, cur), {})
        cands = [(row[t], t) for t in allowed if t in row and t != cur]
        return max(cands) if cands else None

    rise, cur, seen = [("S0", entry_state, entry_pr)], entry_state, \
        {entry_state}
    for _ in range(len(shown)):
        e = top("growth", cur, [s for s in shown if s not in seen])
        if e is None or e[0] < FLOOR:
            break
        rise.append((cur, e[1], e[0]))
        seen.add(e[1])
        cur = e[1]
    deepest = max(seen, key=ALL6.index, default=None)
    fall, cur, back = [], deepest, set()
    if deepest:
        for _ in range(len(shown) + 1):
            allowed = [s for s in shown if s not in back] + ["S0"]
            e = top("recovery", cur, allowed)
            if e is None or (e[1] != "S0" and e[0] < FLOOR):
                e = top("recovery", cur, ["S0"])
                if e:
                    fall.append((cur, "S0", e[0]))
                break
            fall.append((cur, e[1], e[0]))
            if e[1] == "S0":
                break
            back.add(e[1])
            cur = e[1]
    return rise, fall


def bezier_edge(ax, p0, p1, color, ls, lw, ppx, ppy, rx, ry, bow=0.16):
    """Curved edge between two node centres, bowing left of travel in
    display space (up for rightward growth, down for leftward recovery),
    with a tangent-aligned arrowhead where the curve exits the target."""
    x0, y0 = p0
    x1, y1 = p1
    dxd, dyd = (x1 - x0) * ppx, (y1 - y0) * ppy
    L = float(np.hypot(dxd, dyd))
    if L < 1e-9:
        return
    nx, ny = -dyd / L, dxd / L
    cx = (x0 + x1) / 2 + nx * bow * L / ppx
    cy = (y0 + y1) / 2 + ny * bow * L / ppy
    t = np.linspace(0, 1, 200)
    bx = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1
    by = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1
    ax.plot(bx, by, color=color, ls=ls, lw=lw, zorder=2,
            solid_capstyle="round")
    outside = ((bx - x1) / rx) ** 2 + ((by - y1) / ry) ** 2 > 1.5
    if not outside.any():
        return
    ti = int(np.where(outside)[0].max())
    txd = (2 * (1 - t[ti]) * (cx - x0) + 2 * t[ti] * (x1 - cx)) * ppx
    tyd = (2 * (1 - t[ti]) * (cy - y0) + 2 * t[ti] * (y1 - cy)) * ppy
    ang = np.degrees(np.arctan2(tyd, txd))
    ax.plot(bx[ti], by[ti], marker=(3, 0, ang - 90), ms=2.2 + lw,
            color=color, zorder=3, linestyle="none")


def draw_cell(ax, occ, rise, fall, header, sub_header, accent,
              cell_w, cell_h, show_ylab, show_xlab=True):
    xs = {s: float(i) for i, s in enumerate(ALL6)}
    ymax = 0.88
    ax.set_xlim(-0.6, 5.6)
    ax.set_ylim(0, ymax)
    if show_xlab:
        ax.set_xticks(range(6), ALL6, fontsize=5.4)
    else:
        ax.set_xticks(range(6), [""] * 6)
    ax.tick_params(axis="y", labelsize=5.4, length=2, pad=1.5)
    ax.tick_params(axis="x", length=2, pad=1.5)
    ax.spines[["top", "right"]].set_visible(False)
    if show_ylab:
        ax.set_ylabel("share of active frames", fontsize=6)
    ppx = cell_w * 72 / 6.2
    ppy = cell_h * 72 / ymax

    def node_pos(st):
        # S0 is not a learned state and its share is on a different base, so
        # it anchors the baseline rather than taking a height.
        return (xs[st], 0.0) if st == "S0" else (xs[st], min(occ[st], 0.82))

    def node_s(st):
        # One size for every node. Height alone carries occupancy; sizing the
        # markers by the same quantity would encode it twice.
        return 86.0

    def node_r_pt(st):
        return np.sqrt(node_s(st)) / 2.0

    for frm, to, pr in rise:
        r = node_r_pt(to)
        bezier_edge(ax, node_pos(frm), node_pos(to), DARK, "-",
                    0.45 + 1.7 * pr, ppx, ppy, r / ppx, r / ppy)
    for frm, to, pr in fall:
        r = node_r_pt(to)
        bezier_edge(ax, node_pos(frm), node_pos(to), REC, "--",
                    0.45 + 1.7 * pr, ppx, ppy, r / ppx, r / ppy)
    ax.axhline(0.0, color="#d1d5db", lw=0.6, zorder=1)
    drawn = {s for s in STATES if occ[s] >= DRAW_FLOOR}
    drawn |= {t for _, t, _ in rise} | {t for _, t, _ in fall}
    drawn.discard("S0")
    for st in ALL6:
        x, y = node_pos(st)
        if st == "S0":
            ax.scatter([x], [y], s=150, marker="s", facecolor="#f3f4f6",
                       edgecolor="#6b7280", linewidth=0.8, zorder=4)
            ax.text(x, y, st, ha="center", va="center", fontsize=4.4,
                    fontweight="bold", color="#374151", zorder=5)
            continue
        if st not in drawn:
            continue
        ax.scatter([x], [y], s=node_s(st), facecolor="white",
                   edgecolor=accent, linewidth=0.9, zorder=4)
        ax.text(x, y, st, ha="center", va="center", fontsize=4.4,
                fontweight="bold", color="#111827", zorder=5)
    ax.set_title(f"{header}\n{sub_header}", fontsize=5.8,
                 fontweight="bold", color=accent, pad=2.5)


def main():
    paths.ensure(OUT)
    import sys
    regimes = REGIMES
    out_name = "fig4_regime_pathways"
    if "--offpeak" in sys.argv:      # single-column SI variant
        regimes = ["offpeak"]
        out_name = "figS_offpeak_pathways"

    ft = pd.read_csv(STATE / "frame_state_table.csv.gz",
                     usecols=["event_id", "day", "frame_index", "state",
                              "A", "phase", "peak_cov_km",
                              "dominant_substrate_type"])
    reg = event_regimes(ft)
    ft = ft.merge(reg.rename("regime"), left_on="event_id",
                  right_index=True)

    # Rendered at the final printed width, so every point size and line
    # weight below is literal on paper.
    fig_w = TEXT_W_IN * len(regimes) / 4 if len(regimes) > 1 \
        else TEXT_W_IN * 0.42
    fig_h = 5.9 if len(regimes) > 1 else 5.9
    fig, axes = plt.subplots(len(CLASSES), len(regimes),
                             figsize=(fig_w, fig_h), dpi=200,
                             squeeze=False)
    top = 0.945 if len(regimes) > 1 else 0.925
    fig.subplots_adjust(left=0.075, right=0.99, top=top, bottom=0.055,
                        hspace=0.42, wspace=0.13)
    cell_w = fig_w * 0.90 / len(regimes)
    cell_h = fig_h * 0.85 / len(CLASSES)

    side = {}
    for i, (cls, title, accent) in enumerate(CLASSES):
        for j, regime in enumerate(regimes):
            sub = ft[ft["dominant_substrate_type"] == cls]
            if regime != "All":
                sub = sub[sub["regime"] == regime]
            occ, prob, ent, ent_pr, p_exit, peak_km, n_ev = cell_data(sub)
            rise, fall = backbone(occ, prob, ent, ent_pr)
            draw_cell(axes[i, j], occ, rise, fall,
                      f"{title} | {REGIME_TITLE[regime]}",
                      f"n = {n_ev:,}   peak {peak_km:.1f} km   "
                      f"p(exit) {p_exit:.2f}",
                      accent, cell_w, cell_h, show_ylab=(j == 0),
                      show_xlab=(i == len(CLASSES) - 1))
            side[f"{cls}|{regime}"] = {
                "n": n_ev, "peak_km": round(peak_km, 2),
                "p_exit": round(p_exit, 3),
                "occupancy": {s: round(occ[s], 4) for s in ALL6},
                "rise": [[a, b, round(p, 4)] for a, b, p in rise],
                "fall": [[a, b, round(p, 4)] for a, b, p in fall]}

    # the two keys are laid out relative to the panel grid, so the
    # single-column supplementary variant does not overlap them
    if len(regimes) > 1:
        fig.text(0.075, 0.988, "solid: growth", fontsize=6.5, color=DARK,
                 fontweight="bold")
        fig.text(0.20, 0.988, "dashed: recovery", fontsize=6.5, color=REC,
                 fontweight="bold")
    else:
        fig.text(0.12, 0.980, "solid: growth", fontsize=6.5, color=DARK,
                 fontweight="bold", va="top")
        fig.text(0.42, 0.980, "dashed: recovery", fontsize=6.5, color=REC,
                 fontweight="bold", va="top")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{out_name}.{ext}", facecolor="white")
    plt.close(fig)
    (OUT / f"{out_name}.json").write_text(
        json.dumps(side, indent=1))
    print(f"fig4 -> {OUT / 'fig4_regime_pathways.png'}", flush=True)


if __name__ == "__main__":
    main()
