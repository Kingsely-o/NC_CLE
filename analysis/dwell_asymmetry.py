"""Dwell times and growth-recovery asymmetry of the learned state alphabet.

Closes the transition-structure loop of the paper: state dwell times (are
the states occupied regimes or instantaneous labels?), the growth-recovery
path asymmetry I_asym (main-text Eq. 9), its residual against the
time-reversed growth chain (Eq. 10), and the expected recovery path length
L_rec (Eq. 8). Transition matrices use strictly adjacent frames, including
S0 and self-transitions, with the source frame defining the phase.
The archived transition_probabilities.csv permits gaps and is not used for
these current-paper results. Output: <CLE_OUT>/downstream/dwell_asymmetry.json.
"""
from __future__ import annotations

import itertools
import json
import pathlib

import numpy as np
import pandas as pd

from cle import paths
from cle.config import FRAME_MINUTES
from cle.transitions import adjacent_steps, count_matrix, row_normalise, supported_rows

STATE = paths.STATE_DIR
OUT = paths.DOWNSTREAM_DIR



def resolution() -> list[str]:
    """The state alphabet, read from the catalogue rather than assumed."""
    catalog = pd.read_csv(paths.state_file(paths.STATE_CATALOG))
    return [f"S{i}" for i in range(len(catalog))]


def matrices(trans: pd.DataFrame, phase: str,
             states: list[str]) -> tuple[np.ndarray, np.ndarray]:
    n = len(states)
    prob = np.zeros((n, n))
    cnt = np.zeros((n, n))
    sel = trans[(trans["group"] == "overall") & (trans["phase"] == phase)]
    for _, r in sel.iterrows():
        i, j = int(r["from_state"][1:]), int(r["to_state"][1:])
        prob[i, j] = r["probability"]
        cnt[i, j] = r["count"]
    return prob, cnt


def phase_matrices(frames: pd.DataFrame, states: list[str]):
    """Formation/recovery probabilities and counts without bridging gaps."""
    steps = adjacent_steps(frames)
    index = {state: i for i, state in enumerate(states)}
    source = steps["state"].map(index).to_numpy(dtype=int)
    destination = steps["next_state"].map(index).to_numpy(dtype=int)
    formation = steps["is_growth"].to_numpy(dtype=bool)
    gc = count_matrix(source, destination, formation, len(states))
    rc = count_matrix(source, destination, ~formation, len(states))
    return row_normalise(gc), row_normalise(rc), gc, rc


def main() -> None:
    STATES = resolution()
    fr = pd.read_csv(STATE / "frame_state_table.csv.gz",
                     usecols=["event_id", "frame_index", "state", "A", "phase"])
    G, R, Gc, Rc = phase_matrices(fr, STATES)
    N = len(STATES)
    supported = supported_rows(Gc, Rc)

    # I_asym (Eq. 9): row-averaged total variation over supported rows
    i_asym = float(np.mean([0.5 * np.abs(G[i] - R[i]).sum() for i in supported]))

    # time reversal of the growth chain (Eq. 10), renormalised row-wise
    pi = Gc.sum(axis=1)
    pi = pi / pi.sum()
    Grev = np.zeros((N, N))
    for i in range(N):
        if pi[i] > 0:
            Grev[i] = pi * G[:, i] / pi[i]
    rs = Grev.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    Grev = Grev / rs
    residual = float(np.mean([0.5 * np.abs(Grev[i] - R[i]).sum() for i in supported]))

    # L_rec (Eq. 8): expected steps to S0 under the recovery chain
    Q = R[1:, 1:]
    lrec = np.linalg.solve(np.eye(N - 1) - Q, np.ones(N - 1))
    l_rec = {STATES[i + 1]: round(float(v), 2) for i, v in enumerate(lrec)}

    # dwell: mean consecutive-frame run length per state over active frames
    act = fr[fr["A"] > 0].sort_values(["event_id", "frame_index"])
    runs: dict[str, list[int]] = {s: [] for s in STATES}
    for _, g in act.groupby("event_id"):
        for s, grp in itertools.groupby(g["state"]):
            runs[s].append(len(list(grp)))
    dwell = {s: {"mean_frames": round(float(np.mean(v)), 2),
                 "mean_minutes": round(float(np.mean(v)) * FRAME_MINUTES, 1),
                 "n_runs": len(v)}
             for s, v in runs.items() if len(v) >= 50}

    active_dwell = [d["mean_minutes"] for s, d in dwell.items() if s != "S0"]
    payload = {
        "transition_convention": "strictly adjacent frames; source-frame phase; includes S0 and self-transitions",
        "I_asym_row_avg_tv": round(i_asym, 3),
        "reversal_residual_row_avg_tv": round(residual, 3),
        "supported_rows": [STATES[i] for i in supported],
        "L_rec_expected_steps_to_S0": l_rec,
        "dwell_by_state": dwell,
        "dwell_range_minutes_active": [min(active_dwell), max(active_dwell)],
    }
    (paths.ensure(OUT) / "dwell_asymmetry.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
