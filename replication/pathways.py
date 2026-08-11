"""State pathway statistics for a replication corpus.

Everything one pathway panel needs, from a labelled frame table, under the
walk convention of the main analysis:

  * occupancy = each state's share of the corpus's active frames
  * growth and recovery transition matrices over S0..SK, births and deaths
    included (the first frame of an event is a true birth, the last a true
    dissolution)
  * the growth walk: from S0 to the modal entry state, then repeatedly the
    most probable growth-phase transition into a state not yet visited,
    stopping when the best such transition falls below 0.025
  * the recovery walk: from the DEEPEST state of the growth walk (states
    are ordered by extent, so the deepest visited state is max(walk), not
    the last step), following the most probable recovery-phase transitions
    to S0
  * peak, the median over events of the square root of peak congested
    area, converted with the corpus's ground sampling: a linear-equivalent
    size, not a diameter
  * p(exit), the share of recovery-phase transitions from congested
    states that land directly in S0

The growth-walk stopping floor is absolute while off-diagonal
probabilities are scaled by dwell, so `backbone_depth` also evaluates a
dwell-invariant variant in which the self-transition is removed and the
row renormalised; a terminus that moves between the two variants must not
be read as a substrate property.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from replication import config as C

P_FLOOR = 0.025          # growth-walk stopping probability (Methods)
OCC_FLOOR = 0.05         # omit a state below this share unless on a pathway


def cell_stats(frames: pd.DataFrame, k: int,
               ground_sampling_m: float = 1.0) -> dict:
    """All quantities one pathway panel needs.

    frames: the event keys, `frame_idx`, `ffp`, a `state` column in 1..K,
    and `area`, the frame's congested area in squared grid units. Growth
    phase = source frame strictly before the event's peak (ffp < 0).
    """
    ordered = frames.sort_values(C.EVENT_KEYS + ["frame_idx"]).reset_index(
        drop=True)
    states = ordered["state"].to_numpy()
    keys = (ordered[C.EVENT_KEYS[0]].astype(str) + "|"
            + ordered[C.EVENT_KEYS[1]].astype(str)).to_numpy()
    index = ordered["frame_idx"].to_numpy()
    from_peak = ordered["ffp"].to_numpy()
    same = (keys[1:] == keys[:-1]) & (index[1:] == index[:-1] + 1)
    growth_src = from_peak[:-1] < 0
    first = np.r_[True, keys[1:] != keys[:-1]]
    last = np.r_[keys[1:] != keys[:-1], True]

    growth = np.zeros((k + 1, k + 1))
    recovery = np.zeros((k + 1, k + 1))
    np.add.at(growth, (states[:-1][same & growth_src],
                       states[1:][same & growth_src]), 1)
    np.add.at(recovery, (states[:-1][same & ~growth_src],
                         states[1:][same & ~growth_src]), 1)
    np.add.at(growth, (np.zeros(int(first.sum()), int), states[first]), 1)
    np.add.at(recovery, (states[last], np.zeros(int(last.sum()), int)), 1)

    def row_normalise(counts):
        totals = counts.sum(1, keepdims=True)
        return np.divide(counts, totals, out=np.zeros_like(counts),
                         where=totals > 0)

    Pg, Pr = row_normalise(growth), row_normalise(recovery)
    occ = np.bincount(states, minlength=k + 1)[1:] / len(states)

    # --- growth walk -----------------------------------------------------
    walk = [int(np.argmax(growth[0, 1:])) + 1]          # modal entry state
    while True:
        row = Pg[walk[-1]].copy()
        row[0] = 0.0
        for visited in walk:
            row[visited] = 0.0
        nxt = int(np.argmax(row))
        if row[nxt] < P_FLOOR:
            break
        walk.append(nxt)

    # --- recovery walk, from the deepest state of the growth walk --------
    deepest = max(walk)
    rec, seen = [deepest], {deepest}
    while rec[-1] != 0:
        row = Pr[rec[-1]].copy()
        for visited in seen - {0}:
            row[visited] = 0.0
        nxt = int(np.argmax(row))
        if row[nxt] <= 0:
            break
        rec.append(nxt)
        seen.add(nxt)
        if len(rec) > k + 2:
            break

    on_path = set(walk) | set(rec)
    shown = [s for s in range(1, k + 1)
             if occ[s - 1] >= OCC_FLOOR or s in on_path]

    peak = frames.groupby(C.EVENT_KEYS)["area"].max()
    peak_km = float(np.median(np.sqrt(peak.to_numpy())
                              * ground_sampling_m / 1000.0))
    from_congested = recovery[1:].sum()
    p_exit = (float(recovery[1:, 0].sum() / from_congested)
              if from_congested else np.nan)

    return dict(occ=occ, Pg=Pg, Pr=Pr, walk=walk, rec=rec, shown=shown,
                n_events=int(frames.groupby(C.EVENT_KEYS).ngroups),
                peak_km=peak_km, p_exit=p_exit, kstar=k,
                mean_self_transition=float(np.mean(
                    [Pg[i, i] for i in range(1, k + 1)
                     if Pg[i].sum() > 0])))


def backbone_depth(Pg: np.ndarray, dwell_invariant: bool,
                   floor: float = P_FLOOR) -> int:
    """Deepest state of the growth walk, under the absolute stopping rule
    or the dwell-invariant variant (self-transition removed, row
    renormalised)."""
    walk = [int(np.argmax(Pg[0, 1:])) + 1]
    while True:
        row = Pg[walk[-1]].copy()
        row[0] = 0.0
        if dwell_invariant:
            row[walk[-1]] = 0.0
            total = row.sum()
            if total <= 0:
                break
            row = row / total
        for visited in walk:
            row[visited] = 0.0
        nxt = int(np.argmax(row))
        if row[nxt] < floor:
            break
        walk.append(nxt)
    return max(walk)
