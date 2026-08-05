"""Step 1 of the geometric-availability check: is the dominance contrast an
occupancy effect?

Dominance is a connectivity property of the congested subgraph, and
connectivity is judged on the road substrate. A congested set that fills a
larger fraction of its substrate is more likely to form one component on any
graph, so a class contrast in dominance could follow from a class contrast in
how full the substrate is rather than from anything about how congestion
propagates.

The occupancy that the main analysis already carries (`A`) is normalised in
the footprint buffer, which inherits the event's own extent and shape, so it
cannot serve as the control: a fragmented footprint sweeps a larger buffer and
so reports a lower occupancy by construction. This script rebuilds occupancy
against the fixed-radius discs anchored at each event's onset centroid
(<CLE_OUT>/onset_windows), whose road length cannot inherit either, and
then asks how much of the published contrast survives holding it fixed.

Three readings, because a covariate that is partly the mechanism can be
over-controlled:

* descriptive, how far the class gap in occupancy shrinks when the denominator
  stops being endogenous;
* parametric, the class and closedness models with log occupancy added;
* non-parametric, corridor against gridded inside pooled quartiles of
  exogenous occupancy, the occupancy analogue of the published size matching.

Repertoire is carried through every reading as a control outcome: it is not a
connectivity measure, so it should be far less exposed.

Writes <CLE_OUT>/dynamics/occupancy_control.json.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu, spearmanr

from cle import paths

STATE = paths.STATE_DIR
V7 = paths.WINDOW_DIR
OUT = paths.DYNAMICS_DIR

RADII = ["0.3", "0.5", "0.8", "1.0"]
PRIMARY_RADIUS = "0.5"
COVARIATES = "log_extent + sin_h + cos_h + weekend"
CLASS_ORDER = ["linear_corridor", "radial", "mixed_chaotic", "grid_like",
               "organic"]
CLASS_LABEL = {"linear_corridor": "corridor", "radial": "radial",
               "mixed_chaotic": "mixed", "grid_like": "gridded",
               "organic": "organic"}
OPEN_CLASS, CLOSED_CLASS = "linear_corridor", "grid_like"
OUTCOMES = ("dominance_share", "repertoire")


# --------------------------------------------------------------- event table

def build_events() -> pd.DataFrame:
    """One row per event, carrying both occupancy denominators.

    The congested length of a frame is recovered from the Extent descriptor,
    `size = log(1 + length_km)`, so the numerator never passes through a
    window of any kind.
    """
    frames = pd.read_csv(
        STATE / "frame_state_table.csv.gz",
        usecols=["event_id", "state", "A", "Rmax", "size"])
    signatures = pd.read_csv(
        STATE / "event_substrate_signatures.csv",
        usecols=["event_id", "alpha", "peak_cov_km", "peak_ts", "day",
                 "centroid_x", "centroid_y", "dominant_substrate_type",
                 "substrate_length_km"]).set_index("event_id")

    active = frames[frames["A"] > 0].assign(
        congested_km=lambda d: np.expm1(d["size"]))
    by_event = active.groupby("event_id")

    events = signatures.copy()
    events["repertoire"] = by_event["state"].nunique().reindex(events.index)
    events["dominance_share"] = by_event["Rmax"].apply(
        lambda s: (s >= 0.80).mean()).reindex(events.index)
    events["mean_congested_km"] = by_event["congested_km"].mean().reindex(
        events.index)

    discs = pd.read_csv(V7 / "onset_window_signatures.csv").set_index(
        "event_id")
    for radius in RADII:
        events[f"disc_km_{radius}"] = discs[f"r{radius}_length_km"].reindex(
            events.index)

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
    events["klass"] = events["dominant_substrate_type"].map(CLASS_LABEL)

    # Endogenous denominator: the footprint buffer the main text uses.
    events["occ_buffer"] = (events["mean_congested_km"]
                            / events["substrate_length_km"])
    # Exogenous denominators: fixed-radius discs at the onset centroid.
    for radius in RADII:
        events[f"occ_disc_{radius}"] = (events["mean_congested_km"]
                                        / events[f"disc_km_{radius}"])
    events["log_occ"] = np.log(events[f"occ_disc_{PRIMARY_RADIUS}"])

    keep = events["dominant_substrate_type"].isin(CLASS_ORDER)
    return events[keep].dropna(
        subset=["repertoire", "dominance_share", "z_alpha", "log_occ"])


# ------------------------------------------------------------------- helpers

def _fit(formula: str, data: pd.DataFrame):
    return smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["cell"]})


def _term(result, name: str) -> dict:
    ci = result.conf_int().loc[name]
    return {"coef": float(result.params[name]),
            "ci": [float(ci[0]), float(ci[1])],
            "p": float(result.pvalues[name])}


# ----------------------------------------------------- reading 1, descriptive

def occupancy_profile(events: pd.DataFrame) -> dict:
    """How much of the class gap in occupancy is the endogenous denominator."""
    columns = ["occ_buffer"] + [f"occ_disc_{r}" for r in RADII]
    out = {"per_class_median": {}, "corridor_over_gridded": {},
           "spearman_with_alpha": {}}
    for column in columns:
        medians = events.groupby("klass")[column].median()
        out["per_class_median"][column] = {
            CLASS_LABEL[c]: round(float(medians[CLASS_LABEL[c]]), 5)
            for c in CLASS_ORDER}
        out["corridor_over_gridded"][column] = round(
            float(medians[CLASS_LABEL[OPEN_CLASS]]
                  / medians[CLASS_LABEL[CLOSED_CLASS]]), 3)
        rho, p = spearmanr(events["alpha"], events[column])
        out["spearman_with_alpha"][column] = {"rho": round(float(rho), 4),
                                              "p": float(p)}
    return out


# ------------------------------------------------------ reading 2, parametric

def adjusted_models(events: pd.DataFrame) -> dict:
    """Class and closedness contrasts, with and without log occupancy."""
    data = events.copy()
    data["klass_c"] = pd.Categorical(data["dominant_substrate_type"],
                                     categories=CLASS_ORDER)
    two = data[data["dominant_substrate_type"].isin(
        [OPEN_CLASS, CLOSED_CLASS])].copy()
    two["gridded"] = (two["dominant_substrate_type"]
                      == CLOSED_CLASS).astype(float)

    out = {}
    for outcome in OUTCOMES:
        entry = {"class_contrasts": {}, "closedness": {}, "two_class": {}}
        for tag, extra in (("baseline", ""), ("plus_occupancy", " + log_occ")):
            result = _fit(f"{outcome} ~ C(klass_c) + {COVARIATES}{extra}",
                          data)
            entry["class_contrasts"][tag] = {
                CLASS_LABEL[name.split("T.")[1].rstrip("]")]:
                    _term(result, name)
                for name in result.params.index
                if name.startswith("C(klass_c)")}
            entry["closedness"][tag] = _term(
                _fit(f"{outcome} ~ z_alpha + {COVARIATES}{extra}", data),
                "z_alpha")
            entry["two_class"][tag] = _term(
                _fit(f"{outcome} ~ gridded + {COVARIATES}{extra}", two),
                "gridded")
        out[outcome] = entry
    return out


# -------------------------------------------------- reading 3, non-parametric

def occupancy_matched(events: pd.DataFrame) -> dict:
    """Corridor against gridded inside pooled quartiles of exogenous
    occupancy, the occupancy analogue of the published size matching."""
    data = events.copy()
    data["occ_quartile"] = pd.qcut(data[f"occ_disc_{PRIMARY_RADIUS}"], 4,
                                   labels=["Q1", "Q2", "Q3", "Q4"])
    out = {}
    for outcome in OUTCOMES:
        rows = {}
        for quartile in ["Q1", "Q2", "Q3", "Q4"]:
            block = data[data["occ_quartile"] == quartile]
            corridor = block[block["dominant_substrate_type"]
                             == OPEN_CLASS][outcome].dropna()
            gridded = block[block["dominant_substrate_type"]
                            == CLOSED_CLASS][outcome].dropna()
            row = {"n_corridor": int(len(corridor)),
                   "n_gridded": int(len(gridded)),
                   "corridor": round(float(corridor.mean()), 4)
                   if len(corridor) else None,
                   "gridded": round(float(gridded.mean()), 4)
                   if len(gridded) else None}
            if len(corridor) > 10 and len(gridded) > 10:
                row["gap"] = round(float(corridor.mean() - gridded.mean()), 4)
                row["p"] = float(mannwhitneyu(corridor, gridded).pvalue)
            rows[quartile] = row
        out[outcome] = rows
    return out


# ------------------------------------------------- reading 4, the mechanism

def _partial_spearman(x: pd.Series, y: pd.Series, z: pd.Series) -> tuple:
    """Rank partial correlation of x and y given z, with a t-test p-value."""
    from scipy.stats import t as t_dist
    ranks = np.column_stack([s.rank().to_numpy() for s in (x, y, z)])
    corr = np.corrcoef(ranks, rowvar=False)
    r_xy, r_xz, r_yz = corr[0, 1], corr[0, 2], corr[1, 2]
    partial = (r_xy - r_xz * r_yz) / np.sqrt(
        (1 - r_xz ** 2) * (1 - r_yz ** 2))
    df = len(x) - 3
    t_stat = partial * np.sqrt(df / max(1e-12, 1 - partial ** 2))
    return float(partial), float(2 * t_dist.sf(abs(t_stat), df))


def within_class_channel(events: pd.DataFrame) -> dict:
    """Does occupancy predict the outcome once class is held fixed?

    Two readings per class. The raw rank correlation is mixed in sign, but
    it is confounded by event size: within a class occupancy rises steeply
    with congested extent while dominance falls with it. The size-adjusted
    reading partials on log peak extent, and under it the association is
    positive in every class under both denominators, so the channel is real
    at fixed size. What the raw reading shows is that size confounding can
    mask it, not that it is absent. The decisive question is therefore
    whether the channel carries the class contrast, which the matched-pairs
    analysis answers by holding occupancy and size fixed simultaneously.
    """
    out = {"within_class": {}, "marginal": {}, "alpha_overlap": {}}
    for column in ("occ_disc_0.5", "occ_buffer"):
        rho, p = spearmanr(events[column], events["dominance_share"])
        out["marginal"][column] = {
            "dominance_share": {"rho": round(float(rho), 4), "p": float(p)}}
        rho, p = spearmanr(events[column], events["repertoire"])
        out["marginal"][column]["repertoire"] = {"rho": round(float(rho), 4),
                                                 "p": float(p)}
        rows = {}
        for klass, block in events.groupby("klass"):
            entry = {"n": int(len(block))}
            for outcome in OUTCOMES:
                rho, p = spearmanr(block[column], block[outcome])
                partial, partial_p = _partial_spearman(
                    block[column], block[outcome], block["log_extent"])
                entry[outcome] = {
                    "rho": round(float(rho), 4), "p": float(p),
                    "partial_rho_given_size": round(partial, 4),
                    "partial_p": float(partial_p)}
            rho_size, _ = spearmanr(block[column], block["log_extent"])
            rho_dom_size, _ = spearmanr(block["dominance_share"],
                                        block["log_extent"])
            entry["rho_occ_size"] = round(float(rho_size), 4)
            entry["rho_dom_size"] = round(float(rho_dom_size), 4)
            rows[klass] = entry
        out["within_class"][column] = rows

    # Common support: the two contrasted classes barely share closedness, so
    # how much of the alpha range can carry the comparison at all?
    deciles = events.assign(decile=pd.qcut(events["alpha"], 10, labels=False))
    for decile, block in deciles.groupby("decile"):
        corridor = block[block["dominant_substrate_type"] == OPEN_CLASS]
        gridded = block[block["dominant_substrate_type"] == CLOSED_CLASS]
        if len(corridor) < 10 or len(gridded) < 10:
            continue
        out["alpha_overlap"][f"decile_{int(decile)}"] = {
            "n_corridor": int(len(corridor)), "n_gridded": int(len(gridded)),
            "dominance_gap": round(
                float(corridor["dominance_share"].mean()
                      - gridded["dominance_share"].mean()), 4)}
    out["alpha_overlap"]["supported_deciles"] = len(
        [k for k in out["alpha_overlap"] if k.startswith("decile_")])
    return out


# --------------------------------------------------------------------- report

def main() -> None:
    events = build_events()
    events = events[np.isfinite(events["occ_disc_0.5"])
                    & np.isfinite(events["occ_buffer"])]
    report = {
        "n_events": int(len(events)),
        "primary_radius_km": float(PRIMARY_RADIUS),
        "occupancy_profile": occupancy_profile(events),
        "adjusted_models": adjusted_models(events),
        "occupancy_matched": occupancy_matched(events),
        "within_class_channel": within_class_channel(events),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "occupancy_control.json"
    path.write_text(json.dumps(report, indent=1))

    profile = report["occupancy_profile"]
    print(f"n = {report['n_events']} events\n")
    print("=== mean-active occupancy, by denominator ===")
    for column, medians in profile["per_class_median"].items():
        ratio = profile["corridor_over_gridded"][column]
        rho = profile["spearman_with_alpha"][column]["rho"]
        body = "  ".join(f"{k} {v:.4f}" for k, v in medians.items())
        print(f"{column:16s} {body}   corridor/gridded {ratio:.2f}x  "
              f"rho(alpha) {rho:+.3f}")

    print("\n=== size-adjusted contrasts, before and after log occupancy ===")
    for outcome, entry in report["adjusted_models"].items():
        print(f"\n[{outcome}]")
        base = entry["class_contrasts"]["baseline"]
        plus = entry["class_contrasts"]["plus_occupancy"]
        for klass in base:
            b, a = base[klass], plus[klass]
            print(f"  {klass:9s} {b['coef']:+.4f} -> {a['coef']:+.4f}  "
                  f"({100 * a['coef'] / b['coef']:5.1f}% retained, "
                  f"p {a['p']:.1e})")
        for tag in ("two_class", "closedness"):
            b, a = entry[tag]["baseline"], entry[tag]["plus_occupancy"]
            print(f"  {tag:9s} {b['coef']:+.4f} -> {a['coef']:+.4f}  "
                  f"({100 * a['coef'] / b['coef']:5.1f}% retained, "
                  f"p {a['p']:.1e})")

    print("\n=== corridor vs gridded within exogenous-occupancy quartiles ===")
    for outcome, rows in report["occupancy_matched"].items():
        print(f"\n[{outcome}]")
        for quartile, row in rows.items():
            if "gap" not in row:
                print(f"  {quartile}: unsupported "
                      f"(corridor n={row['n_corridor']}, "
                      f"gridded n={row['n_gridded']})")
                continue
            print(f"  {quartile}: corridor {row['corridor']:.3f} "
                  f"(n={row['n_corridor']}) vs gridded {row['gridded']:.3f} "
                  f"(n={row['n_gridded']}), gap {row['gap']:+.3f}, "
                  f"p={row['p']:.2e}")

    channel = report["within_class_channel"]
    print("\n=== does occupancy predict dominance WITHIN a class? ===")
    for column, rows in channel["within_class"].items():
        marginal = channel["marginal"][column]["dominance_share"]["rho"]
        body = "  ".join(
            f"{k} {v['dominance_share']['rho']:+.3f}"
            f"{'*' if v['dominance_share']['p'] < 0.05 else ' '}"
            for k, v in rows.items())
        print(f"{column:14s} raw     {body}   (marginal {marginal:+.3f})")
        body = "  ".join(
            f"{k} {v['dominance_share']['partial_rho_given_size']:+.3f}"
            f"{'*' if v['dominance_share']['partial_p'] < 0.05 else ' '}"
            for k, v in rows.items())
        print(f"{'':14s} partial {body}   (given log peak extent)")
    supported = channel["alpha_overlap"]["supported_deciles"]
    print(f"\ncorridor and gridded share only {supported} of 10 closedness "
          f"deciles at n>=10 each")
    for key, row in channel["alpha_overlap"].items():
        if key.startswith("decile_"):
            print(f"  {key}: gap {row['dominance_gap']:+.3f} "
                  f"(n {row['n_corridor']}/{row['n_gridded']})")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
