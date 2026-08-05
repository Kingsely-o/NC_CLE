"""Per-regime dominance comparisons, corridor against gridded.

Dominance is compared between corridor and gridded events within each demand regime. An event's regime is the clock time of its first active frame, assigned by the same rule as the pathway matrix, and the comparison is the two-sided Mann-Whitney used for the per-regime repertoire tests.

Writes <CLE_OUT>/downstream/per_regime_dominance_tests.json.
"""
from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd
from scipy.stats import mannwhitneyu

from figures.fig_regime_pathways import event_regimes  # noqa: E402

from cle import paths


def main() -> None:
    ft = pd.read_csv(paths.STATE_DIR /
                     "frame_state_table.csv.gz",
                     usecols=["event_id", "day", "frame_index", "state",
                              "A", "phase", "peak_cov_km",
                              "dominant_substrate_type"])
    reg = event_regimes(ft)
    ev = pd.read_csv(paths.DYNAMICS_DIR / "event_dynamics_table.csv")
    ev = ev.merge(reg.rename("regime"), left_on="event_id",
                  right_index=True)
    out = {"test": "two-sided Mann-Whitney, corridor vs gridded, "
                   "dominance share per event; regime = clock time of "
                   "first active frame (event_regimes)"}
    for regime in ("All", "AM", "PM", "Weekend"):
        sub = ev if regime == "All" else ev[ev["regime"] == regime]
        sub = sub[sub["dominant_substrate_type"].isin(
            ["linear_corridor", "grid_like"])]
        a = sub[sub["dominant_substrate_type"] == "linear_corridor"][
            "dominance_share"]
        b = sub[sub["dominant_substrate_type"] == "grid_like"][
            "dominance_share"]
        out[regime] = {
            "corridor_mean": round(float(a.mean()), 4),
            "gridded_mean": round(float(b.mean()), 4),
            "n_corridor": int(len(a)), "n_gridded": int(len(b)),
            "p": float(mannwhitneyu(a, b).pvalue)}
    path = (paths.ensure(paths.DOWNSTREAM_DIR)
            / "per_regime_dominance_tests.json")
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
