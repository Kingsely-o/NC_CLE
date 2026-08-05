"""Table 2 ingredients: growth-recovery irreversibility by fabric and regime.

I_asym(group) is the row-averaged total variation distance between the
growth-phase and recovery-phase transition matrices (6x6 over S0..S5),
rows supported in both phases. I = 0 means recovery re-uses the growth
transition structure exactly; larger I means the two phases take different
routes through the states.

Class-level values come from the pipeline's transition_probabilities.csv
(groups type:<cls>), the same source as the published pooled value 0.075.
Regime-level values are recomputed from the frame table (full-sequence
consecutive transitions, source-frame phase collapse); the script first
VALIDATES that this recomputation reproduces the pipeline's class-level
values, so the two routes share one convention.

Also assembles per-class: modal entry, backbone chains (fig4 artifact),
per-step exit probability, median peak-to-free-flow recovery and residual
durations, and the returned-to-S0 rate (constraint artifacts).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from cle import paths
from cle.config import FRAME_MINUTES

STATE = paths.STATE_DIR
OUT = paths.FIG_DIR
ALL6 = [f"S{i}" for i in range(6)]
GROWTH_PHASES = {"onset", "growth", "peak_plateau"}
CLASSES = ["linear_corridor", "radial", "grid_like", "organic",
           "mixed_chaotic"]
MIN_ROW = 50          # row support required in BOTH phases
REGIMES = ["AM", "PM", "Weekend", "offpeak"]


def iasym_from_pipeline(trans: pd.DataFrame, group: str):
    n = len(ALL6)
    out = {}
    for phase in ("growth", "recovery"):
        prob = np.zeros((n, n))
        cnt = np.zeros((n, n))
        sel = trans[(trans["group"] == group) & (trans["phase"] == phase)]
        for _, r in sel.iterrows():
            i, j = int(r["from_state"][1:]), int(r["to_state"][1:])
            prob[i, j] = r["probability"]
            cnt[i, j] = r["count"]
        out[phase] = (prob, cnt)
    G, Gc = out["growth"]
    R, Rc = out["recovery"]
    supp = [i for i in range(n)
            if Gc[i].sum() >= MIN_ROW and Rc[i].sum() >= MIN_ROW]
    if not supp:
        return np.nan, 0
    tv = float(np.mean([0.5 * np.abs(G[i] - R[i]).sum() for i in supp]))
    return tv, len(supp)


def iasym_from_frames(sub: pd.DataFrame):
    seq = sub.sort_values(["event_id", "frame_index"])
    same = seq["event_id"].to_numpy()[1:] == seq["event_id"].to_numpy()[:-1]
    consec = seq["frame_index"].to_numpy()[1:] == \
        seq["frame_index"].to_numpy()[:-1] + 1
    ok = same & consec
    frm = seq["state"].to_numpy()[:-1][ok]
    to = seq["state"].to_numpy()[1:][ok]
    grow = np.isin(seq["phase"].to_numpy()[:-1][ok], list(GROWTH_PHASES))
    n = len(ALL6)
    idx = {s: i for i, s in enumerate(ALL6)}
    mats = {}
    for name, mask in (("g", grow), ("r", ~grow)):
        m = np.zeros((n, n))
        for a, b in zip(frm[mask], to[mask]):
            m[idx[a], idx[b]] += 1
        mats[name] = m
    Gc, Rc = mats["g"], mats["r"]
    G = np.divide(Gc, Gc.sum(1, keepdims=True),
                  out=np.zeros_like(Gc), where=Gc.sum(1, keepdims=True) > 0)
    R = np.divide(Rc, Rc.sum(1, keepdims=True),
                  out=np.zeros_like(Rc), where=Rc.sum(1, keepdims=True) > 0)
    supp = [i for i in range(n)
            if Gc[i].sum() >= MIN_ROW and Rc[i].sum() >= MIN_ROW]
    if not supp:
        return np.nan, 0
    tv = float(np.mean([0.5 * np.abs(G[i] - R[i]).sum() for i in supp]))
    return tv, len(supp)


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


def main():
    paths.ensure(OUT)
    trans = pd.read_csv(STATE / "transition_probabilities.csv")
    ft = pd.read_csv(STATE / "frame_state_table.csv.gz",
                     usecols=["event_id", "day", "frame_index", "state",
                              "A", "phase", "dominant_substrate_type"])
    reg = event_regimes(ft)
    ft = ft.merge(reg.rename("regime"), left_on="event_id",
                  right_index=True)

    print("=== convention validation: pipeline CSV vs frame recompute ===")
    pooled_pipe, _ = iasym_from_pipeline(trans, "overall")
    pooled_frames, _ = iasym_from_frames(ft)
    print(f"overall: pipeline {pooled_pipe:.3f} | frames "
          f"{pooled_frames:.3f}")
    for cls in CLASSES:
        a, ra = iasym_from_pipeline(trans, f"type:{cls}")
        b, rb = iasym_from_frames(ft[ft["dominant_substrate_type"] == cls])
        print(f"{cls}: pipeline {a:.3f} ({ra} rows) | frames {b:.3f} "
              f"({rb} rows)")

    print("\n=== I_asym by class x regime (frame convention) ===")
    table = {}
    for cls in CLASSES:
        row = {}
        sub_all = ft[ft["dominant_substrate_type"] == cls]
        row["All"], row["All_rows"] = iasym_from_frames(sub_all)
        for rg in REGIMES:
            v, nr = iasym_from_frames(sub_all[sub_all["regime"] == rg])
            row[rg], row[f"{rg}_rows"] = v, nr
        table[cls] = row
        print(cls, {k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in row.items()})

    # day-blocked bootstrap CIs for I: per-day transition count matrices,
    # resample days with replacement, recompute row-avg TV
    def day_matrices(sub: pd.DataFrame):
        seq = sub.sort_values(["event_id", "frame_index"])
        same = seq["event_id"].to_numpy()[1:] == \
            seq["event_id"].to_numpy()[:-1]
        consec = seq["frame_index"].to_numpy()[1:] == \
            seq["frame_index"].to_numpy()[:-1] + 1
        ok = same & consec
        frm = seq["state"].to_numpy()[:-1][ok]
        to = seq["state"].to_numpy()[1:][ok]
        day = seq["day"].to_numpy()[:-1][ok]
        grow = np.isin(seq["phase"].to_numpy()[:-1][ok],
                       list(GROWTH_PHASES))
        idx = {s: i for i, s in enumerate(ALL6)}
        days = sorted(set(day))
        G = np.zeros((len(days), 6, 6))
        R = np.zeros((len(days), 6, 6))
        drow = {d: k for k, d in enumerate(days)}
        for a, b, d, g in zip(frm, to, day, grow):
            (G if g else R)[drow[d], idx[a], idx[b]] += 1
        return G, R

    def iasym_counts(Gc, Rc):
        G = np.divide(Gc, Gc.sum(1, keepdims=True), out=np.zeros_like(Gc),
                      where=Gc.sum(1, keepdims=True) > 0)
        R = np.divide(Rc, Rc.sum(1, keepdims=True), out=np.zeros_like(Rc),
                      where=Rc.sum(1, keepdims=True) > 0)
        supp = [i for i in range(6)
                if Gc[i].sum() >= MIN_ROW and Rc[i].sum() >= MIN_ROW]
        if not supp:
            return np.nan
        return float(np.mean([0.5 * np.abs(G[i] - R[i]).sum()
                              for i in supp]))

    rng = np.random.default_rng(42)
    ci = {}
    for cls in CLASSES:
        G, R = day_matrices(ft[ft["dominant_substrate_type"] == cls])
        nd = G.shape[0]
        draws = []
        for _ in range(500):
            w = rng.choice(nd, nd, replace=True)
            draws.append(iasym_counts(G[w].sum(0), R[w].sum(0)))
        draws = np.array([d for d in draws if np.isfinite(d)])
        ci[cls] = [float(np.percentile(draws, 2.5)),
                   float(np.percentile(draws, 97.5))]
        print(f"I CI {cls}: [{ci[cls][0]:.3f}, {ci[cls][1]:.3f}]")

    fig4 = json.loads((OUT / "fig4_regime_pathways.json").read_text())
    rec = pd.read_csv(paths.DOWNSTREAM_DIR / "recovery" /
                      "recovery_dynamics_by_substrate.csv")
    print("\n=== per-class assembly for Table 2 ===")
    assembly = {}
    for cls in CLASSES:
        cell = fig4[f"{cls}|All"]
        r = rec[rec["substrate_type"] == cls].iloc[0]
        assembly[cls] = {
            "rise": cell["rise"], "fall": cell["fall"],
            "p_exit": cell["p_exit"], "peak_km": cell["peak_km"],
            "n": cell["n"],
            "I_All": round(table[cls]["All"], 3),
            "I_CI95": [round(ci[cls][0], 3), round(ci[cls][1], 3)],
            "I_regimes": {rg: round(table[cls][rg], 3)
                          for rg in REGIMES},
            "median_recovery_min": float(r["median_recovery_duration_min"]),
            "median_time_to_S0_after_peak_min":
                float(r["median_time_to_first_S0_after_peak_min"]),
            "returned_rate": float(r["returned_to_S0_after_peak_rate"]),
        }
        print(cls, json.dumps(assembly[cls]))
    (OUT / "table2_irreversibility.json").write_text(
        json.dumps({"iasym": table, "assembly": assembly,
                    "convention": "full-sequence consecutive transitions, "
                    "source-frame phase collapse, 6x6 incl S0, rows with "
                    ">=50 transitions in both phases, row-avg TV"},
                   indent=1))
    print(f"\n-> {OUT / 'table2_irreversibility.json'}")


if __name__ == "__main__":
    main()
