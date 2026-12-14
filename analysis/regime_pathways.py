"""Timing regimes and pathway backbones (Main Fig. 5 and Main Table 2).

event_regimes() assigns each event to the AM peak, PM peak, weekend or
weekday off-peak regime from the clock time of its first active frame.
cell_data() summarises one class-by-regime cell: active-frame state
occupancy, adjacent-frame transition rows by lifecycle phase, entry state
and exit probability. backbone() reads the formation and recovery pathways
off those rows. The five displayed classes exclude the six tributary events.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cle.config import FRAME_MINUTES

ALL6 = [f"S{i}" for i in range(6)]
STATES = ALL6[1:]
GROWTH_PHASES = {"onset", "growth", "peak_plateau"}
CLASSES = [
    ("linear_corridor", "Corridor", "#e07b39"),
    ("radial", "Radial", "#3b6bb5"),
    ("grid_like", "Gridded", "#3d8b4f"),
    ("organic", "Organic", "#2a8a8c"),
    ("mixed_chaotic", "Mixed", "#7b5cb8"),
]
REGIMES = ["All", "AM", "PM", "Weekend"]
REGIME_TITLE = {"All": "all events", "AM": "AM peak", "PM": "PM peak",
                "Weekend": "weekend", "offpeak": "weekday off-peak"}
FLOOR = 0.025       # minimum transition probability for a backbone step
WALK_FLOOR = 0.02   # minimum occupancy for a state to join the backbone walk
DRAW_FLOOR = 0.05   # minimum occupancy for a state to be drawn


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
    """Active-frame occupancy, full-sequence transitions and event summaries.

    S0 retains its all-frame occupancy for reference, but is drawn only as
    a baseline anchor. Source-frame phase defines each adjacent transition.
    """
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
