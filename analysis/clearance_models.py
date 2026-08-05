"""Cell-clustered refit of the clearance models quoted in the Discussion.

The Discussion quotes the T2/T2b closedness-clearance coefficients with 95%
intervals clustered on 2 km cells ("as throughout"), but the only artefact
on disk (<CLE_OUT>/downstream/closedness_models.json) carries HC3 intervals, and the original
cell-clustered run left no artefact. This script re-derives the quoted
numbers with full provenance:

* outcome: log time from peak to first S0 frame, uncensored events only
  (time > 0), from <CLE_OUT>/downstream/recovery/recovery_event_outcomes.csv;
* T2b: z(alpha) + z(log(1+peak extent)) + hour sin/cos + weekend;
* T2:  T2b + z(log(1+total event duration)), the specification that
  contains the outcome;
* errors clustered on the same 2 km cells as every other event-level
  model (event_dynamics_table.csv column `cell`);
* plus the unconditional Spearman of alpha with the raw clearance time.

Writes <CLE_OUT>/downstream/clearance_cell_clustered_refit.json.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

from cle import paths

V8 = paths.DYNAMICS_DIR
DS = paths.DOWNSTREAM_DIR
TCOL = "time_from_peak_to_first_S0_min"


def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def main() -> None:
    paths.ensure(V8)
    ev = pd.read_csv(V8 / "event_dynamics_table.csv")
    oc = pd.read_csv(DS / "constraint/recovery_event_outcomes.csv",
                     usecols=["event_id", TCOL])
    sig = pd.read_csv(paths.STATE_DIR /
                      "event_substrate_signatures.csv",
                      usecols=["event_id", "duration_min"])
    m = ev.merge(oc, on="event_id").merge(sig, on="event_id")
    m = m[pd.to_numeric(m[TCOL], errors="coerce") > 0].copy()
    m["z_log_cov"] = zscore(m["log_extent"].astype(float))
    m["z_log_dur"] = zscore(np.log1p(m["duration_min"].astype(float)))
    y = np.log(pd.to_numeric(m[TCOL]).to_numpy(float))

    def fit(cols: list[str]) -> dict:
        X = sm.add_constant(m[cols].astype(float).to_numpy())
        r = sm.OLS(y, X).fit(cov_type="cluster",
                             cov_kwds={"groups": m["cell"]})
        i = 1 + cols.index("z_alpha")
        lo, hi = r.conf_int()[i]
        return {"coef": float(r.params[i]), "ci": [float(lo), float(hi)],
                "p": float(r.pvalues[i]), "covariates": cols}

    rho, sp = spearmanr(m["alpha"], pd.to_numeric(m[TCOL]))
    out = {
        "n_events": int(len(m)),
        "n_cells": int(m["cell"].nunique()),
        "censored_excluded": int(6003 - len(m)),
        "T2b_no_duration": fit(
            ["z_alpha", "z_log_cov", "sin_h", "cos_h", "weekend"]),
        "T2_with_duration": fit(
            ["z_alpha", "z_log_cov", "sin_h", "cos_h", "weekend",
             "z_log_dur"]),
        "unconditional_spearman": {"rho": float(rho), "p": float(sp)},
    }
    path = DS / "closedness/clearance_cell_clustered_refit.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
