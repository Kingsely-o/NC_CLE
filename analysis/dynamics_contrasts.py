"""v8: the four dynamics contrasts, on window-free, size-matched footings.

Rebuilds every quantitative claim the manuscript makes about how congestion
life cycles differ across local road-network structures, under one set of
conventions:

* Dominance is measured as the share of an event's ACTIVE frames whose
  largest congested component holds at least 80% of the congested length.
  Unlike the thresholded archetype it carries no occupancy floor, so it
  cannot inherit the substrate window in whose road length that floor was
  normalised.
* One size covariate everywhere: log(1 + peak congested extent in km), the
  Extent descriptor of main-text Table 1.
* One inference default everywhere: standard errors clustered on 2 km
  spatial cells, with day-clustered and HC3 variants reported alongside.

Writes <CLE_OUT>/dynamics/dynamics_contrasts.json.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu

from cle import paths
from cle.config import CELL_SIZE

STATE = paths.STATE_DIR
OUT = paths.DYNAMICS_DIR

DOMINANCE_THRESHOLD = 0.80
BOOTSTRAP_DRAWS = 400
PERMUTATION_DRAWS = 200
MIN_ROW_TRANSITIONS = 50
SEED = 42

CLASS_ORDER = ["linear_corridor", "radial", "mixed_chaotic", "grid_like",
               "organic"]
CLASS_LABEL = {"linear_corridor": "corridor", "radial": "radial",
               "mixed_chaotic": "mixed", "grid_like": "gridded",
               "organic": "organic"}
STATES = ["S0", "S1", "S2", "S3", "S4", "S5"]
GROWTH_PHASES = {"onset", "growth", "peak_plateau"}
RECOVERY_PHASES = {"recovery", "residual"}


# --------------------------------------------------------------- event table

def build_events() -> pd.DataFrame:
    """One row per event, carrying every outcome and covariate we model."""
    frames = pd.read_csv(
        STATE / "frame_state_table.csv.gz",
        usecols=["event_id", "frame_index", "state", "phase", "A", "Rmax"])
    signatures = pd.read_csv(
        STATE / "event_substrate_signatures.csv",
        usecols=["event_id", "alpha", "peak_cov_km", "peak_ts", "day",
                 "centroid_x", "centroid_y", "dominant_substrate_type"])
    signatures = signatures.set_index("event_id")

    active = frames[frames["A"] > 0]
    by_event = active.groupby("event_id")
    peak_rows = active.loc[by_event["A"].idxmax()].set_index("event_id")

    events = signatures.copy()
    events["repertoire"] = by_event["state"].nunique().reindex(events.index)
    events["dominance_share"] = by_event["Rmax"].apply(
        lambda s: (s >= DOMINANCE_THRESHOLD).mean()).reindex(events.index)
    events["dominance_at_peak"] = (
        peak_rows["Rmax"] >= DOMINANCE_THRESHOLD).astype(float).reindex(
            events.index)
    for state in ("S2", "S5"):
        share = active.assign(hit=active["state"].eq(state)).groupby(
            "event_id")["hit"].mean()
        events[f"share_{state}"] = share.reindex(events.index)

    # The published outcome, kept so the manuscript can report the decomposition.
    events["giant_published"] = by_event.apply(
        lambda d: float(((d["Rmax"] >= DOMINANCE_THRESHOLD)
                         & (d["A"] >= 0.03)).any()),
        include_groups=False).reindex(events.index)
    events["ever_dominant"] = by_event["Rmax"].max().ge(
        DOMINANCE_THRESHOLD).astype(float).reindex(events.index)

    events["z_alpha"] = ((events["alpha"] - events["alpha"].mean())
                         / events["alpha"].std())
    events["log_extent"] = np.log1p(events["peak_cov_km"])
    peak_time = pd.to_datetime(events["peak_ts"])
    hour = peak_time.dt.hour + peak_time.dt.minute / 60.0
    events["sin_h"] = np.sin(2 * np.pi * hour / 24.0)
    events["cos_h"] = np.cos(2 * np.pi * hour / 24.0)
    events["weekend"] = pd.to_datetime(
        events["day"]).dt.dayofweek.ge(5).astype(float)
    events["cell"] = (
        (events["centroid_x"] // CELL_SIZE).astype(int).astype(str) + "_"
        + (events["centroid_y"] // CELL_SIZE).astype(int).astype(str))
    events["size_quartile"] = pd.qcut(events["peak_cov_km"], 4,
                                      labels=["Q1", "Q2", "Q3", "Q4"])
    events["klass"] = events["dominant_substrate_type"].map(CLASS_LABEL)
    return events.dropna(subset=["repertoire", "dominance_share", "z_alpha"])


# ------------------------------------------------------------------- helpers

COVARIATES = "log_extent + sin_h + cos_h + weekend"


def _fit(formula: str, data: pd.DataFrame, groups: pd.Series):
    return smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": groups})


def _term(result, name: str) -> dict:
    ci = result.conf_int().loc[name]
    return {"coef": float(result.params[name]),
            "ci": [float(ci[0]), float(ci[1])],
            "p": float(result.pvalues[name])}


def size_matched_table(events: pd.DataFrame, metric: str) -> dict:
    """Class means and corridor-versus-gridded tests inside size quartiles."""
    out = {"means": {}, "tests": {}}
    for quartile in ["Q1", "Q2", "Q3", "Q4"]:
        block = events[events["size_quartile"] == quartile]
        out["means"][quartile] = {
            CLASS_LABEL[c]: round(float(block[
                block["dominant_substrate_type"] == c][metric].mean()), 4)
            for c in CLASS_ORDER
            if (block["dominant_substrate_type"] == c).sum() > 0}
        corridor = block[block["dominant_substrate_type"]
                         == "linear_corridor"][metric].dropna()
        gridded = block[block["dominant_substrate_type"]
                        == "grid_like"][metric].dropna()
        if len(corridor) > 10 and len(gridded) > 10:
            out["tests"][quartile] = {
                "n_corridor": int(len(corridor)),
                "n_gridded": int(len(gridded)),
                "p": float(mannwhitneyu(corridor, gridded).pvalue)}
    return out


def class_model(events: pd.DataFrame, metric: str) -> dict:
    """Size-adjusted class contrasts against corridor, cell-clustered."""
    data = events[events["dominant_substrate_type"].isin(CLASS_ORDER)].copy()
    data["klass_c"] = pd.Categorical(data["dominant_substrate_type"],
                                     categories=CLASS_ORDER)
    result = _fit(f"{metric} ~ C(klass_c) + {COVARIATES}", data, data["cell"])
    contrasts = {}
    for name in result.params.index:
        if name.startswith("C(klass_c)"):
            key = name.split("T.")[1].rstrip("]")
            contrasts[CLASS_LABEL[key]] = _term(result, name)
    return {"reference": "corridor", "n": int(result.nobs),
            "contrasts": contrasts,
            "unadjusted_means": {
                CLASS_LABEL[c]: round(float(data[
                    data["dominant_substrate_type"] == c][metric].mean()), 4)
                for c in CLASS_ORDER}}


def closedness_model(events: pd.DataFrame, metric: str) -> dict:
    """The continuous ordering, under three clustering choices."""
    out = {}
    for tag, groups in (("2 km cell", events["cell"]),
                        ("day", events["day"])):
        out[tag] = _term(_fit(f"{metric} ~ z_alpha + {COVARIATES}",
                              events, groups), "z_alpha")
    hc3 = smf.ols(f"{metric} ~ z_alpha + {COVARIATES}",
                  data=events).fit(cov_type="HC3")
    out["HC3"] = _term(hc3, "z_alpha")
    deciles = events.assign(
        decile=pd.qcut(events["alpha"], 10, labels=False)).groupby(
            "decile")[metric].mean()
    out["decile_profile"] = [round(float(v), 4) for v in deciles]
    return out


def repertoire_gap(events: pd.DataFrame) -> dict:
    """The corridor-versus-gridded repertoire gap under four inference regimes
    and two out-of-sample splits, all on the unified size covariate."""
    two = events[events["dominant_substrate_type"].isin(
        ["linear_corridor", "grid_like"])].copy()
    two["gridded"] = (two["dominant_substrate_type"]
                      == "grid_like").astype(float)
    formula = f"repertoire ~ gridded + {COVARIATES}"

    out = {"n": int(len(two)), "regimes": {}}
    out["regimes"]["HC3"] = _term(
        smf.ols(formula, data=two).fit(cov_type="HC3"), "gridded")
    for tag, groups in (("day", two["day"]), ("2 km cell", two["cell"])):
        out["regimes"][tag] = _term(_fit(formula, two, groups), "gridded")

    rng = np.random.default_rng(SEED)
    cells = two["cell"].unique()
    blocks = {c: two[two["cell"] == c] for c in cells}
    draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        sample = pd.concat([blocks[c] for c in
                            rng.choice(cells, len(cells), replace=True)])
        if sample["gridded"].nunique() > 1:
            draws.append(smf.ols(formula,
                                 data=sample).fit().params["gridded"])
    draws = np.array(draws)
    out["regimes"]["spatial bootstrap"] = {
        "coef": float(draws.mean()),
        "ci": [float(np.percentile(draws, 2.5)),
               float(np.percentile(draws, 97.5))],
        "share_at_or_below_zero": float((draws <= 0).mean())}

    median_x = two["centroid_x"].median()
    days = sorted(two["day"].unique())
    for tag, block in (("west to east", two[two["centroid_x"] > median_x]),
                       ("first to second half",
                        two[two["day"].isin(days[len(days) // 2:])])):
        out.setdefault("holdouts", {})[tag] = {
            "n": int(len(block)),
            **_term(_fit(formula, block, block["cell"]), "gridded")}
    return out


# ------------------------------------------------------- irreversibility

def transition_matrix(src: np.ndarray, dst: np.ndarray,
                      mask: np.ndarray) -> np.ndarray:
    """6x6 transition counts over the selected steps."""
    counts = np.zeros((len(STATES), len(STATES)))
    np.add.at(counts, (src[mask], dst[mask]), 1)
    return counts


def row_average_tv(growth: np.ndarray, recovery: np.ndarray,
                   rows: list[int]) -> float:
    distances = []
    for r in rows:
        g, c = growth[r].sum(), recovery[r].sum()
        if g == 0 or c == 0:
            continue
        distances.append(0.5 * np.abs(growth[r] / g - recovery[r] / c).sum())
    return float(np.mean(distances)) if distances else float("nan")


def irreversibility(events: pd.DataFrame) -> dict:
    """I on each class's own supported rows and on the common row set, with a
    day-blocked bootstrap and a within-class permutation null, so the values
    can be compared across classes at all.

    Steps are strictly adjacent frames, matching the one sampling step of
    main-text Eq. 7; consecutive recorded rows that bridge a gap are not
    counted.
    """
    frames = pd.read_csv(STATE / "frame_state_table.csv.gz",
                         usecols=["event_id", "frame_index", "state", "phase",
                                  "day"])
    frames = frames.sort_values(["event_id", "frame_index"])
    frames["next_state"] = frames.groupby("event_id")["state"].shift(-1)
    frames["step"] = frames.groupby("event_id")["frame_index"].diff(-1)
    frames = frames[frames["step"] == -1]           # strictly adjacent only
    frames["klass"] = frames["event_id"].map(
        events["dominant_substrate_type"])
    frames = frames.dropna(subset=["next_state", "klass"])

    index = {s: i for i, s in enumerate(STATES)}
    frames["si"] = frames["state"].map(index).astype(int)
    frames["di"] = frames["next_state"].map(index).astype(int)
    frames["is_growth"] = frames["phase"].isin(GROWTH_PHASES).to_numpy()

    per_class, supported = {}, {}
    for klass in CLASS_ORDER:
        block = frames[frames["klass"] == klass]
        src, dst = block["si"].to_numpy(), block["di"].to_numpy()
        grow = block["is_growth"].to_numpy()
        growth = transition_matrix(src, dst, grow)
        recovery = transition_matrix(src, dst, ~grow)
        rows = [i for i in range(len(STATES))
                if growth[i].sum() >= MIN_ROW_TRANSITIONS
                and recovery[i].sum() >= MIN_ROW_TRANSITIONS]
        supported[klass] = rows
        per_class[klass] = {"block": block, "growth": growth,
                            "recovery": recovery, "rows": rows}

    common = sorted(set.intersection(*(set(r) for r in supported.values())))
    rng = np.random.default_rng(SEED)
    out = {"common_rows": [STATES[i] for i in common],
           "step_rule": "strictly adjacent frames", "classes": {}}

    for klass in CLASS_ORDER:
        entry = per_class[klass]
        block = entry["block"]
        src, dst = block["si"].to_numpy(), block["di"].to_numpy()
        grow = block["is_growth"].to_numpy()
        days = block["day"].to_numpy()

        own = row_average_tv(entry["growth"], entry["recovery"],
                             entry["rows"])
        shared = row_average_tv(entry["growth"], entry["recovery"], common)

        unique_days = np.unique(days)
        draws = []
        for _ in range(500):
            pick = rng.choice(unique_days, len(unique_days), replace=True)
            keep = np.concatenate([np.flatnonzero(days == d) for d in pick])
            g = transition_matrix(src[keep], dst[keep], grow[keep])
            c = transition_matrix(src[keep], dst[keep], ~grow[keep])
            value = row_average_tv(g, c, entry["rows"])
            if np.isfinite(value):
                draws.append(value)
        draws = np.array(draws)

        null = []
        for _ in range(PERMUTATION_DRAWS):
            shuffled = rng.permutation(grow)
            g = transition_matrix(src, dst, shuffled)
            c = transition_matrix(src, dst, ~shuffled)
            value = row_average_tv(g, c, common)
            if np.isfinite(value):
                null.append(value)
        null = np.array(null)

        out["classes"][CLASS_LABEL[klass]] = {
            "I_own_rows": round(own, 4),
            "own_rows": [STATES[i] for i in entry["rows"]],
            "ci_own_rows": [round(float(np.percentile(draws, 2.5)), 4),
                            round(float(np.percentile(draws, 97.5)), 4)],
            "I_common_rows": round(shared, 4),
            "null_mean": round(float(null.mean()), 4),
            "I_common_minus_null": round(shared - float(null.mean()), 4),
            # one-sided upper-tail permutation p for the common-rows value
            # against the within-class phase-permutation null; with B draws
            # the smallest attainable value is 1/(B+1).
            "p_permutation_common_rows": float(
                (1 + int((null >= shared).sum())) / (1 + len(null))),
            "n_null_draws": int(len(null)),
            "n_transitions": int(len(src)),
        }
    return out


# ------------------------------------------------------------------- driver

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    events = build_events()

    report = {
        "conventions": {
            "dominance": "share of active frames with Rmax >= 0.80; no "
                         "occupancy floor, so the outcome does not depend on "
                         "the substrate window",
            "size_covariate": "log(1 + peak congested extent in km), the "
                              "Extent descriptor of main-text Table 1",
            "inference": f"standard errors clustered on {CELL_SIZE:g} km spatial "
                         "cells unless stated",
            "n_events": int(len(events)),
        },
        "decomposition_of_published_outcome": {},
        "size_matched": {},
        "class_models": {},
        "closedness": {},
        "repertoire_gap": repertoire_gap(events),
        "irreversibility": irreversibility(events),
    }

    deciles = events.assign(decile=pd.qcut(events["alpha"], 10, labels=False))
    report["decomposition_of_published_outcome"] = {
        "ever_dominant_all_events": round(
            float(events["ever_dominant"].mean()), 4),
        "giant_published_all_events": round(
            float(events["giant_published"].mean()), 4),
        "by_decile": {
            "ever_dominant": [round(float(v), 4) for v in
                              deciles.groupby("decile")["ever_dominant"].mean()],
            "giant_published": [
                round(float(v), 4) for v in
                deciles.groupby("decile")["giant_published"].mean()],
            "dominance_share": [
                round(float(v), 4) for v in
                deciles.groupby("decile")["dominance_share"].mean()],
            "median_peak_km": [
                round(float(v), 4) for v in
                deciles.groupby("decile")["peak_cov_km"].median()],
        },
    }

    for metric in ("repertoire", "dominance_share", "share_S2", "share_S5"):
        report["size_matched"][metric] = size_matched_table(events, metric)
        report["class_models"][metric] = class_model(events, metric)
    for metric in ("dominance_share", "dominance_at_peak", "repertoire"):
        report["closedness"][metric] = closedness_model(events, metric)

    path = OUT / "dynamics_contrasts.json"
    path.write_text(json.dumps(report, indent=1))
    events.to_csv(OUT / "event_dynamics_table.csv")
    print("wrote", path)

    dom = report["class_models"]["dominance_share"]
    print("\ndominance share, size-adjusted, corridor reference:")
    for name, term in dom["contrasts"].items():
        print(f"  {name:9s} {term['coef']:+.3f} "
              f"[{term['ci'][0]:+.3f},{term['ci'][1]:+.3f}] p={term['p']:.1e}")
    print("\nunadjusted means:", dom["unadjusted_means"])
    print("\nirreversibility (common rows "
          f"{report['irreversibility']['common_rows']}):")
    for name, entry in report["irreversibility"]["classes"].items():
        print(f"  {name:9s} own={entry['I_own_rows']:.3f} "
              f"common={entry['I_common_rows']:.3f} "
              f"null={entry['null_mean']:.3f} "
              f"excess={entry['I_common_minus_null']:+.3f}")


if __name__ == "__main__":
    main()
