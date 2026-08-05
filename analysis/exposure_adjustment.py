"""Exposure adjustment for the repertoire outcome.

The repertoire is a count of distinct learned states over an event's active
frames, so it grows with the number of frames observed (rank correlation
+0.60), and the contrasted classes differ in exposure (mean active frames:
corridor 18, gridded 32, organic 44). No model in the paper carries an
exposure term. This script refits every repertoire contrast with
log(active frames) added to the published covariates, and the dominance
contrasts alongside; dominance is a share of active frames and so is
exposure-normalised by construction.

Writes <CLE_OUT>/dynamics/exposure_adjustment.json.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

from cle import paths

STATE = paths.STATE_DIR
OUT = paths.DYNAMICS_DIR

COVARIATES = "log_extent + sin_h + cos_h + weekend"
CLASS_ORDER = ["linear_corridor", "radial", "mixed_chaotic", "grid_like",
               "organic"]
CLASS_LABEL = {"linear_corridor": "corridor", "radial": "radial",
               "mixed_chaotic": "mixed", "grid_like": "gridded",
               "organic": "organic"}
OUTCOMES = ("repertoire", "dominance_share")


def build_events() -> pd.DataFrame:
    frames = pd.read_csv(
        STATE / "frame_state_table.csv.gz",
        usecols=["event_id", "state", "A", "Rmax"])
    signatures = pd.read_csv(
        STATE / "event_substrate_signatures.csv",
        usecols=["event_id", "alpha", "peak_cov_km", "peak_ts", "day",
                 "centroid_x", "centroid_y",
                 "dominant_substrate_type"]).set_index("event_id")

    active = frames[frames["A"] > 0]
    by_event = active.groupby("event_id")
    events = signatures.copy()
    events["repertoire"] = by_event["state"].nunique().reindex(events.index)
    events["dominance_share"] = by_event["Rmax"].apply(
        lambda s: (s >= 0.80).mean()).reindex(events.index)
    events["n_active"] = by_event.size().reindex(events.index)
    events["log_exposure"] = np.log(events["n_active"])

    events["z_alpha"] = ((events["alpha"] - events["alpha"].mean())
                         / events["alpha"].std())
    events["log_extent"] = np.log1p(events["peak_cov_km"])
    peak_time = pd.to_datetime(events["peak_ts"])
    hour = peak_time.dt.hour + peak_time.dt.minute / 60.0
    events["sin_h"] = np.sin(2 * np.pi * hour / 24.0)
    events["cos_h"] = np.cos(2 * np.pi * hour / 24.0)
    events["weekend"] = pd.to_datetime(
        events["day"]).dt.dayofweek.ge(5).astype(float)
    events["cell"] = ((events["centroid_x"] // 2.0).astype(int).astype(str)
                      + "_" + (events["centroid_y"] // 2.0).astype(int)
                      .astype(str))
    keep = events["dominant_substrate_type"].isin(CLASS_ORDER)
    return events[keep].dropna(subset=["repertoire", "dominance_share",
                                       "z_alpha"])


def _fit(formula: str, data: pd.DataFrame):
    return smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["cell"]})


def _term(result, name: str) -> dict:
    ci = result.conf_int().loc[name]
    return {"coef": float(result.params[name]),
            "ci": [float(ci[0]), float(ci[1])],
            "p": float(result.pvalues[name])}


def main() -> None:
    events = build_events()
    two = events[events["dominant_substrate_type"].isin(
        ["linear_corridor", "grid_like"])].copy()
    two["gridded"] = (two["dominant_substrate_type"]
                      == "grid_like").astype(float)
    events["klass_c"] = pd.Categorical(events["dominant_substrate_type"],
                                       categories=CLASS_ORDER)

    rho, _ = spearmanr(events["repertoire"], events["n_active"])
    report = {
        "n_events": int(len(events)),
        "spearman_repertoire_exposure": round(float(rho), 4),
        "mean_active_frames": {
            CLASS_LABEL[c]: round(float(events.loc[
                events["dominant_substrate_type"] == c, "n_active"].mean()), 1)
            for c in CLASS_ORDER},
        "models": {},
    }

    for outcome in OUTCOMES:
        entry = {}
        for tag, extra in (("baseline", ""),
                           ("plus_exposure", " + log_exposure")):
            entry[tag] = {
                "two_class_gridded": _term(
                    _fit(f"{outcome} ~ gridded + {COVARIATES}{extra}", two),
                    "gridded"),
                "five_class": {
                    CLASS_LABEL[name.split("T.")[1].rstrip("]")]:
                        _term(result, name)
                    for result in [_fit(
                        f"{outcome} ~ C(klass_c) + {COVARIATES}{extra}",
                        events)]
                    for name in result.params.index
                    if name.startswith("C(klass_c)")},
                "closedness": _term(
                    _fit(f"{outcome} ~ z_alpha + {COVARIATES}{extra}",
                         events), "z_alpha"),
            }
        report["models"][outcome] = entry

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "exposure_adjustment.json"
    path.write_text(json.dumps(report, indent=1))

    print(f"n = {report['n_events']}; Spearman(repertoire, exposure) = "
          f"{report['spearman_repertoire_exposure']:+.3f}")
    print("mean active frames:", report["mean_active_frames"])
    for outcome, entry in report["models"].items():
        base, plus = entry["baseline"], entry["plus_exposure"]
        print(f"\n[{outcome}]")
        b, a = base["two_class_gridded"], plus["two_class_gridded"]
        print(f"  two-class gridded  {b['coef']:+.4f} -> {a['coef']:+.4f} "
              f"[{a['ci'][0]:+.4f}, {a['ci'][1]:+.4f}]  p {a['p']:.1e}")
        for klass in ("gridded", "organic"):
            b = base["five_class"][klass]
            a = plus["five_class"][klass]
            print(f"  five-class {klass:8s} {b['coef']:+.4f} -> "
                  f"{a['coef']:+.4f}  p {a['p']:.1e}")
        b, a = base["closedness"], plus["closedness"]
        print(f"  closedness         {b['coef']:+.4f} -> {a['coef']:+.4f}  "
              f"p {a['p']:.1e}")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
