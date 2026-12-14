"""Classify every event's fixed road substrate.

Input   the per-event substrate signatures (docs/input_schema.md): the
        seven raw signature axes, the junction density behind the branch
        axis, and the raw closedness alpha.
Output  <CLE_OUT>/substrate/event_substrate_labels.csv and a report
        carrying the calibration bounds and the class shares.

The classification uses no congestion quantity and no external reference.

    python -m analysis.classify_substrate
    python -m analysis.classify_substrate --signatures path/to/table.csv
"""

from __future__ import annotations

import argparse
import json
import pathlib

import pandas as pd

from cle import paths
from cle.substrate import CLASSES, classify


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signatures", default=None,
                        help="per-event substrate signatures "
                             f"(default: <CLE_INPUT>/{paths.SIGNATURES})")
    arguments = parser.parse_args()

    default = paths.INPUT_DIR / paths.SIGNATURES
    if not arguments.signatures and not default.exists():
        default = paths.STATE_DIR / paths.SIGNATURES   # already-built layer
    source = paths.require(pathlib.Path(arguments.signatures)
                           if arguments.signatures else default)
    signatures = pd.read_csv(source)
    labels, bounds = classify(signatures)

    out_dir = paths.ensure(paths.OUT_DIR / "substrate")
    labels.to_csv(out_dir / "event_substrate_labels.csv", index=False)

    total = len(labels)
    shares = labels["dominant_substrate_type"].value_counts()
    print(f"=== substrate classes (n = {total}) ===")
    for name in CLASSES:
        count = int(shares.get(name, 0))
        print(f"  {name:16s} {count:5d}  {100 * count / total:6.2f}%")

    report = {
        "method": "within-corpus 5th-95th percentile calibration; branch "
                  "axis recomputed from junction density",
        "mixed_margin": 0.03,
        "n_events": int(total),
        "shares": {name: int(shares.get(name, 0)) for name in CLASSES},
        "share_fraction": {name: round(float(shares.get(name, 0)) / total, 4)
                           for name in CLASSES},
        "calibration_bounds_5_95": bounds,
    }
    (out_dir / "substrate_report.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {out_dir / 'event_substrate_labels.csv'}")


if __name__ == "__main__":
    main()
