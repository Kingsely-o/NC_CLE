"""Does the dominance contrast survive an outcome-independent substrate window?

The class labels used in the main text are computed in a buffer drawn around
each event's own footprint, so the window inherits the event's extent and
shape. This script recomputes the labels inside fixed-radius discs anchored
at each event's onset centroid, which cannot inherit either, and asks whether
the dominance contrast holds under the relabelling.

Reuses the self-calibrating classifier of the published window analysis.

Writes <CLE_OUT>/dynamics/dominance_on_discs.json.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from analysis.exogenous_window import selfcal

from cle import paths

V7 = paths.WINDOW_DIR
OUT = paths.DYNAMICS_DIR
RADII = ["0.3", "0.5", "0.8", "1.0"]
OPEN_CLASS, CLOSED_CLASS = "linear_corridor", "grid_like"


def main() -> None:
    paths.ensure(OUT)
    events = pd.read_csv(OUT / "event_dynamics_table.csv").set_index("event_id")
    discs = pd.read_csv(V7 / "onset_window_signatures.csv").set_index(
        "event_id")
    shared = discs.index.intersection(events.index)
    discs, events = discs.loc[shared], events.loc[shared]

    report = {"n_events": int(len(shared)), "published": {}, "discs": {}}
    published = events["dominant_substrate_type"]
    report["published"] = {
        "dominance_share": {
            c: round(float(events.loc[published == c,
                                      "dominance_share"].mean()), 4)
            for c in (OPEN_CLASS, CLOSED_CLASS)},
        "n": {c: int((published == c).sum())
              for c in (OPEN_CLASS, CLOSED_CLASS)},
    }

    for radius in RADII:
        frame = discs.copy()
        labels = selfcal(frame, f"r{radius}")["label"].to_numpy()
        frame["label"] = labels
        agreement = float((labels == published.to_numpy()).mean())

        entry = {"agreement_with_published": round(agreement, 4),
                 "dominance_share": {}, "n": {}}
        for klass in (OPEN_CLASS, CLOSED_CLASS):
            picked = events.loc[frame["label"] == klass, "dominance_share"]
            entry["dominance_share"][klass] = round(float(picked.mean()), 4)
            entry["n"][klass] = int(len(picked))
        opened = events.loc[frame["label"] == OPEN_CLASS, "dominance_share"]
        closed = events.loc[frame["label"] == CLOSED_CLASS, "dominance_share"]
        entry["gap_percentage_points"] = round(
            100 * float(opened.mean() - closed.mean()), 2)
        entry["MW_p"] = float(mannwhitneyu(opened, closed).pvalue)
        report["discs"][f"disc_{radius}km"] = entry

    path = OUT / "dominance_on_discs.json"
    path.write_text(json.dumps(report, indent=1))
    print("wrote", path)
    pub = report["published"]["dominance_share"]
    print(f"published labels: corridor {100 * pub[OPEN_CLASS]:.1f}% vs "
          f"gridded {100 * pub[CLOSED_CLASS]:.1f}%")
    for name, entry in report["discs"].items():
        d = entry["dominance_share"]
        print(f"{name}: corridor {100 * d[OPEN_CLASS]:.1f}% "
              f"(n={entry['n'][OPEN_CLASS]}) vs gridded "
              f"{100 * d[CLOSED_CLASS]:.1f}% (n={entry['n'][CLOSED_CLASS]}), "
              f"gap {entry['gap_percentage_points']:+.1f} pp, "
              f"p={entry['MW_p']:.2e}, "
              f"agreement {entry['agreement_with_published']:.1%}")


if __name__ == "__main__":
    main()
