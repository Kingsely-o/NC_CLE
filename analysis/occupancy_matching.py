"""Step 1b: does the dominance contrast survive occupancy matching that is
tighter than quartiles, and under either denominator?

`occupancy_control.py` leaves two loose ends. Quartile matching can leave
the classes imbalanced inside a quartile, and neither occupancy denominator is
clean on its own:

* the footprint buffer follows the footprint, so a fragmented event sweeps a
  larger window and reports a lower occupancy by construction, which is
  correlated with low dominance directly;
* the fixed disc cannot follow the footprint, but a long corridor event
  extends well past a 0.5 km disc, so its congested length is divided by the
  road length of a window that holds only part of it.

The two biases run in opposite directions, so they bracket rather than agree.
This script reports the contrast under both, and replaces quartile matching
with one-to-one nearest-neighbour matching on log occupancy and log peak
extent inside a caliper, which removes the residual imbalance that quartiles
leave behind.

Writes <CLE_OUT>/dynamics/occupancy_matching.json.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu, wilcoxon

from analysis import occupancy_control as base

from cle import paths

OUT = base.OUT
CALIPER_SD = 0.25
SEED = 42
OPEN_CLASS, CLOSED_CLASS = base.OPEN_CLASS, base.CLOSED_CLASS
OUTCOMES = base.OUTCOMES


def residual_imbalance(events: pd.DataFrame, column: str) -> dict:
    """Class medians of the matching variable inside its own quartiles."""
    data = events.assign(q=pd.qcut(events[column], 4,
                                   labels=["Q1", "Q2", "Q3", "Q4"]))
    out = {}
    for quartile in ["Q1", "Q2", "Q3", "Q4"]:
        block = data[data["q"] == quartile]
        corridor = block[block["dominant_substrate_type"] == OPEN_CLASS]
        gridded = block[block["dominant_substrate_type"] == CLOSED_CLASS]
        out[quartile] = {
            "corridor_median": round(float(corridor[column].median()), 5)
            if len(corridor) else None,
            "gridded_median": round(float(gridded[column].median()), 5)
            if len(gridded) else None,
            "ratio": round(float(corridor[column].median()
                                 / gridded[column].median()), 3)
            if len(corridor) and len(gridded) else None,
            "n_corridor": int(len(corridor)), "n_gridded": int(len(gridded))}
    return out


def nearest_neighbour_match(events: pd.DataFrame, occ_column: str) -> dict:
    """One-to-one greedy matching of corridor to gridded events.

    Each corridor event is paired with the unused gridded event closest in
    standardised (log occupancy, log peak extent), and the pair is kept only
    if that distance falls inside the caliper. Matching without replacement
    keeps every gridded event in at most one pair, so the paired test is a
    genuine paired test.
    """
    data = events.copy()
    data["log_occ_m"] = np.log(data[occ_column])
    axes = ["log_occ_m", "log_extent"]
    standardised = ((data[axes] - data[axes].mean()) / data[axes].std())

    corridor = standardised[data["dominant_substrate_type"] == OPEN_CLASS]
    gridded = standardised[data["dominant_substrate_type"] == CLOSED_CLASS]
    if corridor.empty or gridded.empty:
        return {"n_pairs": 0}

    # Greedy in order of how isolated each corridor event is, so the hardest
    # events claim their partners first.
    corridor_values, gridded_values = corridor.to_numpy(), gridded.to_numpy()
    distances = np.linalg.norm(
        corridor_values[:, None, :] - gridded_values[None, :, :], axis=2)
    order = np.argsort(distances.min(axis=1))[::-1]

    taken: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for i in order:
        candidates = np.argsort(distances[i])
        for j in candidates:
            if j in taken:
                continue
            if distances[i, j] > CALIPER_SD:
                break
            taken.add(int(j))
            pairs.append((i, int(j), float(distances[i, j])))
            break

    if not pairs:
        return {"n_pairs": 0}

    corridor_index = corridor.index.to_numpy()
    gridded_index = gridded.index.to_numpy()
    left = data.loc[corridor_index[[p[0] for p in pairs]]]
    right = data.loc[gridded_index[[p[1] for p in pairs]]]

    out = {"n_pairs": len(pairs),
           "caliper_sd": CALIPER_SD,
           "mean_pair_distance": round(
               float(np.mean([p[2] for p in pairs])), 4),
           "balance": {}}
    for axis, column in (("occupancy", occ_column),
                         ("peak_cov_km", "peak_cov_km")):
        out["balance"][axis] = {
            "corridor_median": round(float(left[column].median()), 5),
            "gridded_median": round(float(right[column].median()), 5)}
    rng = np.random.default_rng(SEED)
    for outcome in OUTCOMES:
        a, b = left[outcome].to_numpy(), right[outcome].to_numpy()
        differences = a - b
        draws = rng.choice(differences, size=(2000, len(differences)),
                           replace=True).mean(axis=1)
        low, high = np.percentile(draws, [2.5, 97.5])
        # The reported test must respect the pairing that the matching was
        # performed to create: the two-sided Wilcoxon
        # signed-rank on the pair differences is the paired counterpart of
        # the paired bootstrap that produces the interval. The unpaired
        # Mann-Whitney is retained under an explicit name so the change is
        # auditable, and is no longer what the manuscript quotes.
        out[outcome] = {
            "corridor": round(float(a.mean()), 4),
            "gridded": round(float(b.mean()), 4),
            "gap": round(float(a.mean() - b.mean()), 4),
            "ci": [round(float(low), 4), round(float(high), 4)],
            "p": float(wilcoxon(differences).pvalue),
            "p_paired_wilcoxon": float(wilcoxon(differences).pvalue),
            "p_unpaired_mannwhitney": float(mannwhitneyu(a, b).pvalue),
            "bootstrap_share_at_or_below_zero": float(
                np.mean(draws <= 0.0))}
    return out


def bracketed_models(events: pd.DataFrame) -> dict:
    """Class contrasts controlling for each occupancy denominator in turn."""
    data = events.copy()
    data["klass_c"] = pd.Categorical(data["dominant_substrate_type"],
                                     categories=base.CLASS_ORDER)
    data["log_occ_buffer"] = np.log(data["occ_buffer"])
    data["log_occ_disc"] = np.log(data["occ_disc_0.5"])
    two = data[data["dominant_substrate_type"].isin(
        [OPEN_CLASS, CLOSED_CLASS])].copy()
    two["gridded"] = (two["dominant_substrate_type"]
                      == CLOSED_CLASS).astype(float)

    specs = {"baseline": "",
             "buffer denominator": " + log_occ_buffer",
             "disc denominator": " + log_occ_disc",
             "both": " + log_occ_buffer + log_occ_disc"}
    out = {}
    for outcome in OUTCOMES:
        entry = {}
        for tag, extra in specs.items():
            full = base._fit(
                f"{outcome} ~ C(klass_c) + {base.COVARIATES}{extra}", data)
            pair = base._fit(
                f"{outcome} ~ gridded + {base.COVARIATES}{extra}", two)
            entry[tag] = {
                "gridded_vs_corridor": base._term(
                    full, "C(klass_c)[T.grid_like]"),
                "two_class": base._term(pair, "gridded"),
                "closedness": base._term(
                    base._fit(f"{outcome} ~ z_alpha + {base.COVARIATES}{extra}",
                              data), "z_alpha")}
        out[outcome] = entry
    return out


def main() -> None:
    paths.ensure(OUT)
    events = base.build_events()
    events = events[np.isfinite(events["occ_disc_0.5"])
                    & np.isfinite(events["occ_buffer"])]

    report = {
        "n_events": int(len(events)),
        "residual_imbalance": {
            "occ_disc_0.5": residual_imbalance(events, "occ_disc_0.5"),
            "occ_buffer": residual_imbalance(events, "occ_buffer")},
        "matched": {
            "disc denominator": nearest_neighbour_match(events,
                                                        "occ_disc_0.5"),
            "buffer denominator": nearest_neighbour_match(events,
                                                          "occ_buffer")},
        "bracketed_models": bracketed_models(events),
    }
    path = OUT / "occupancy_matching.json"
    path.write_text(json.dumps(report, indent=1))

    print(f"n = {report['n_events']} events\n")
    print("=== residual imbalance inside occupancy quartiles ===")
    for column, rows in report["residual_imbalance"].items():
        print(f"[{column}]")
        for quartile, row in rows.items():
            ratio = row["ratio"]
            body = "n/a" if ratio is None else f"{ratio:.2f}x"
            print(f"  {quartile}: corridor {row['corridor_median']} vs "
                  f"gridded {row['gridded_median']}  ({body}; "
                  f"n {row['n_corridor']}/{row['n_gridded']})")

    print("\n=== one-to-one matching on (log occupancy, log peak extent) ===")
    for tag, entry in report["matched"].items():
        if not entry.get("n_pairs"):
            print(f"[{tag}] no pairs inside the caliper")
            continue
        balance = entry["balance"]
        print(f"[{tag}] {entry['n_pairs']} pairs, mean distance "
              f"{entry['mean_pair_distance']:.3f} SD")
        print(f"  balance  occupancy {balance['occupancy']['corridor_median']}"
              f" vs {balance['occupancy']['gridded_median']};  peak km "
              f"{balance['peak_cov_km']['corridor_median']} vs "
              f"{balance['peak_cov_km']['gridded_median']}")
        for outcome in OUTCOMES:
            row = entry[outcome]
            print(f"  {outcome:16s} corridor {row['corridor']:.3f} vs "
                  f"gridded {row['gridded']:.3f}, gap {row['gap']:+.3f}, "
                  f"p={row['p']:.2e}")

    print("\n=== contrasts under each denominator ===")
    for outcome, entry in report["bracketed_models"].items():
        print(f"\n[{outcome}]")
        for tag, row in entry.items():
            print(f"  {tag:20s} "
                  f"gridded {row['gridded_vs_corridor']['coef']:+.4f} "
                  f"(p {row['gridded_vs_corridor']['p']:.1e})   "
                  f"two-class {row['two_class']['coef']:+.4f}   "
                  f"alpha {row['closedness']['coef']:+.4f} "
                  f"(p {row['closedness']['p']:.1e})")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
