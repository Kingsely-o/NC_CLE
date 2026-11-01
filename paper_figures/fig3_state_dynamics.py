"""Reproduce manuscript Fig. 3: state persistence and phase transitions.

The plotting conventions and calculations follow the frozen v9 builder.
The Singapore state table contains 8,947 events over 103 days. Observed
mean dwell times are retained from the frozen reference JSON; the 200
within-event shuffle draws (seed 42), transition matrices, phase-dependence
index, empirical-reversal distance and expected recovery steps are computed
from the externally supplied full frame table. Set SINGAPORE_DATA_ROOT;
the complete input is not distributed. No raw extraction or clustering is run.
"""
from __future__ import annotations

import itertools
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

from helpers.singapore_input import require_full_state_table

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "output"
DWELL_JSON = HERE / "data/dwell_asymmetry_reference.json"

STATES = [f"S{i}" for i in range(1, 6)]
ALL6 = [f"S{i}" for i in range(6)]
GROWTH_PHASES = {"onset", "growth", "peak_plateau"}
DARK = "#1f2937"
REC = "#d1495b"
SCOL = {"S1": matplotlib.colors.to_hex(plt.cm.viridis(0.88)),
        "S2": matplotlib.colors.to_hex(plt.cm.viridis(0.70)),
        "S3": matplotlib.colors.to_hex(plt.cm.viridis(0.50)),
        "S4": matplotlib.colors.to_hex(plt.cm.viridis(0.30)),
        "S5": matplotlib.colors.to_hex(plt.cm.viridis(0.10))}
# 200 draws since the 2026-08-04 audit (was 20): enough resolution for a
# per-state one-sided permutation p at the 1/(B+1) floor, and the same
# count as the dwell shuffle of the two-city replication (fig7_week).
N_SHUFFLE = 200
TEXT_W_IN = 162 / 25.4   # render at the printed width


def run_means(seqs: list[np.ndarray]) -> dict[str, float]:
    tot = {s: [0, 0] for s in STATES}
    for seq in seqs:
        for st, ch in itertools.groupby(seq):
            if st in tot:
                tot[st][0] += len(list(ch))
                tot[st][1] += 1
    return {s: (tot[s][0] / tot[s][1] if tot[s][1] else np.nan)
            for s in STATES}


def main():
    state_table = require_full_state_table()
    OUT.mkdir(parents=True, exist_ok=True)
    ft = pd.read_csv(state_table,
                     usecols=["event_id", "frame_index", "state", "A",
                              "phase"])
    act = ft[ft["A"] > 0].sort_values(["event_id", "frame_index"])
    seqs = [g["state"].to_numpy() for _, g in act.groupby("event_id")]

    dw = json.loads(DWELL_JSON.read_text())
    dwell = {s: dw["dwell_by_state"][s]["mean_minutes"] for s in STATES}
    lrec = dw["L_rec_expected_steps_to_S0"]

    rng = np.random.default_rng(42)
    null_draws = []
    for _ in range(N_SHUFFLE):
        null_draws.append(run_means([rng.permutation(s) for s in seqs]))
    null = {s: 5.0 * float(np.nanmean([d[s] for d in null_draws]))
            for s in STATES}
    # per-state one-sided upper-tail permutation p (observed mean dwell
    # against the shuffle draws) and the number of observed dwell runs,
    # the effective n of this comparison (2026-08-04 audit)
    obs_runs = {s: 0 for s in STATES}
    for seq in seqs:
        for st, ch in itertools.groupby(seq):
            if st in obs_runs:
                obs_runs[st] += 1
    dwell_p = {}
    for s in STATES:
        draws_s = np.array([5.0 * d[s] for d in null_draws])
        dwell_p[s] = float((1 + int((draws_s >= dwell[s]).sum()))
                           / (1 + len(draws_s)))
    shuffle_stats = {"n_shuffle_draws": N_SHUFFLE,
                     "p_one_sided": dwell_p, "n_dwell_runs": obs_runs,
                     "ratio": {s: round(dwell[s] / null[s], 2)
                               for s in STATES}}
    (OUT / "fig3_dwell_shuffle_stats.json").write_text(
        json.dumps(shuffle_stats, indent=1))
    print("dwell shuffle stats", shuffle_stats, flush=True)

    # pooled transition matrices by phase: FULL frame sequence including
    # S0 frames (the shared convention with Fig 4 and Table 2), 6x6,
    # rows normalised over all destinations
    g = ft.sort_values(["event_id", "frame_index"])
    same = g["event_id"].to_numpy()[1:] == g["event_id"].to_numpy()[:-1]
    consec = g["frame_index"].to_numpy()[1:] == \
        g["frame_index"].to_numpy()[:-1] + 1
    ok = same & consec
    frm = g["state"].to_numpy()[:-1][ok]
    to = g["state"].to_numpy()[1:][ok]
    ph = np.where(np.isin(g["phase"].to_numpy()[:-1][ok],
                          list(GROWTH_PHASES)), "growth", "recovery")

    def counts(mask):
        m = np.zeros((6, 6))
        for a, b in zip(frm[mask], to[mask]):
            m[ALL6.index(a), ALL6.index(b)] += 1
        return m

    def normalise(m):
        row = m.sum(axis=1, keepdims=True)
        return np.divide(m, row, out=np.zeros_like(m), where=row > 0)

    C_g = counts(ph == "growth")
    C_r = counts(ph == "recovery")
    P_g = normalise(C_g)
    P_r = normalise(C_r)

    # I_asym, reversal residual and L_rec under the SAME convention
    supp = [i for i in range(6)
            if C_g[i].sum() >= 50 and C_r[i].sum() >= 50]
    i_asym = float(np.mean([0.5 * np.abs(P_g[i] - P_r[i]).sum()
                            for i in supp]))
    P_rev = normalise(C_g.T)          # empirical time reversal of growth
    residual = float(np.mean([0.5 * np.abs(P_rev[i] - P_r[i]).sum()
                              for i in supp]))
    Q = P_r[1:, 1:]                   # congested-to-congested block
    l_rec = np.linalg.solve(np.eye(5) - Q, np.ones(5))
    lrec = {s: float(v) for s, v in zip(STATES, l_rec)}
    print("frame-convention I_asym", round(i_asym, 3),
          "residual", round(residual, 3))
    print("frame-convention L_rec", {s: round(v, 1)
                                     for s, v in lrec.items()})
    dw["I_asym_row_avg_tv"] = round(i_asym, 3)
    dw["reversal_residual_row_avg_tv"] = round(residual, 3)
    summary = {
        "n_events": int(ft["event_id"].nunique()),
        "n_frames": int(len(ft)),
        "n_active_frames": int((ft["A"] > 0).sum()),
        "formation_transition_count": int(C_g.sum()),
        "recovery_transition_count": int(C_r.sum()),
        "supported_source_states": [ALL6[i] for i in supp],
        "formation_counts": C_g.astype(int).tolist(),
        "recovery_counts": C_r.astype(int).tolist(),
        "formation_probabilities": P_g.tolist(),
        "recovery_probabilities": P_r.tolist(),
        "I_asym": i_asym,
        "empirical_reversal_distance": residual,
        "expected_sampling_steps_to_S0": lrec,
        "frozen_mean_dwell_minutes": dwell,
    }
    (OUT / "fig3_transition_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")

    fig, axes2 = plt.subplots(2, 2, figsize=(TEXT_W_IN, TEXT_W_IN * 0.72),
                              dpi=600,
                              height_ratios=[0.72, 1.0])
    fig.subplots_adjust(left=0.085, right=0.90, top=0.95, bottom=0.075,
                        wspace=0.30, hspace=0.20)
    axes = [axes2[0, 0], axes2[0, 1], axes2[1, 0], axes2[1, 1]]

    ax = axes[0]
    xs = np.arange(len(STATES))
    ax.bar(xs, [dwell[s] for s in STATES],
           color=[SCOL[s] for s in STATES], width=0.62, zorder=2)
    ax.scatter(xs, [null[s] for s in STATES], marker="_", s=150,
               color=DARK, linewidth=1.2, zorder=3,
               label="within-event shuffle")
    for i, s in enumerate(STATES):
        ax.text(i, dwell[s] + 0.8, f"{dwell[s] / null[s]:.1f}x",
                ha="center", fontsize=6, color="#4b5563")
    ax.set_xticks(xs, STATES, fontsize=6.5)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_ylabel("mean dwell (min)", fontsize=7)
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("a", loc="left", fontsize=9, fontweight="bold")

    ax = axes[1]
    ax.bar(xs, [lrec[s] for s in STATES],
           color=[SCOL[s] for s in STATES], width=0.62, zorder=2)
    for i, s in enumerate(STATES):
        ax.text(i, lrec[s] + 0.4, f"{lrec[s]:.0f}", ha="center",
                fontsize=6, color="#4b5563")
    ax.set_xticks(xs, STATES, fontsize=6.5)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_ylabel("expected recovery steps to $S_0$", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("b", loc="left", fontsize=9, fontweight="bold")

    for k, (P, ttl) in enumerate([(P_g, "Formation"), (P_r, "Recovery")]):
        ax = axes[2 + k]
        im = ax.imshow(P, cmap="Blues", vmin=0, vmax=0.9)
        ax.set_xticks(range(6), ALL6, fontsize=6.5)
        ax.set_yticks(range(6), ALL6, fontsize=6.5)
        ax.set_xlabel("to", fontsize=7)
        if k == 0:
            ax.set_ylabel("from", fontsize=7)
        for i in range(6):
            for j in range(6):
                if P[i, j] >= 0.05:
                    ax.text(j, i, f"{P[i, j]:.2f}", ha="center",
                            va="center", fontsize=5.6,
                            color="white" if P[i, j] > 0.5 else "#1f2937")
        ax.set_title(ttl, fontsize=7.5, color=DARK, pad=3)
        if k == 0:
            ax.text(-0.24, 1.12, "c", transform=ax.transAxes, fontsize=9,
                    fontweight="bold", color=DARK, va="top")
    cb = fig.colorbar(im, ax=[axes[2], axes[3]], shrink=0.85, pad=0.03)
    cb.set_label("transition probability", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig3_state_dynamics.{ext}", facecolor="white")
    plt.close(fig)
    print({s: round(dwell[s] / null[s], 2) for s in STATES}, flush=True)
    print(f"fig3 -> {OUT / 'fig3_state_dynamics.png'}", flush=True)


if __name__ == "__main__":
    main()
