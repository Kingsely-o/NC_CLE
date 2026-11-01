"""Check route identity matching and reject incomplete or mismatched references."""
from pathlib import Path
import json
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "helpers"))
from frozen_routes import FrozenRoutes  # noqa: E402
from route_v11 import Edge  # noqa: E402


def reference_edges() -> dict:
    """Use independently frozen scientific pathways, not route-table row order."""
    cells = json.loads((HERE / "data/fig5_cell_reference.json").read_text())
    names = {"linear_corridor": "Corridor", "radial": "Radial",
             "mixed_chaotic": "Mixed", "organic": "Organic", "grid_like": "Gridded"}
    regimes = {"All": "all events", "AM": "AM peak", "PM": "PM peak",
               "Weekend": "weekend"}
    result = {}
    for key, value in cells.items():
        cls, regime = key.split("|")
        title = f"{names[cls]} | {regimes[regime]}"
        result[title] = ([Edge(f, t, 0.45 + 1.7 * p, "F")
                          for f, t, p in value["rise"]]
                         + [Edge(f, t, 0.45 + 1.7 * p, "R")
                            for f, t, p in value["fall"]])
    return result


def run_checks() -> dict:
    table = pd.read_csv(HERE / "data/fig5_routing_reference.csv")
    edges = reference_edges()

    def consume(frame):
        routes = FrozenRoutes(frame, set(edges))
        output = {cell: routes.for_cell(cell, items) for cell, items in edges.items()}
        routes.validate_complete()
        return output

    original = consume(table)
    if consume(table.iloc[::-1].reset_index(drop=True)) != original:
        raise AssertionError("Frozen routes depend on CSV row position")

    passed = ["original directed-edge identities", "reordered rows match by identity"]

    def rejects(label, frame):
        try:
            consume(frame)
        except ValueError:
            passed.append(label)
        else:
            raise AssertionError(f"Invalid frozen route input was accepted: {label}")

    rejects("missing route rejected", table.drop(index=0))
    extra = table.iloc[[0]].copy()
    extra.loc[:, "edge"] = "F:S5->S1"
    rejects("extra route rejected", pd.concat([table, extra], ignore_index=True))
    mismatched = table.copy()
    mismatched.loc[0, "edge"] = "R:S0->S3"
    rejects("changed directed-edge identity rejected", mismatched)
    rejects("duplicate route rejected", pd.concat([table, table.iloc[[0]]], ignore_index=True))
    unknown = table.iloc[[0]].copy()
    unknown.loc[:, "cell"] = "Unknown | all events"
    rejects("extra cell rejected", pd.concat([table, unknown], ignore_index=True))
    rejects("missing cell rejected", table[table["cell"] != table.iloc[0]["cell"]])
    bad_index = table.copy()
    bad_index.loc[0, "arrow_idx"] = 200
    rejects("invalid arrow index rejected", bad_index)

    return {"passed": True, "checks": passed, "cells": len(edges), "routes": len(table)}


def main() -> None:
    report = run_checks()
    (HERE / "output").mkdir(parents=True, exist_ok=True)
    (HERE / "output/fig5_route_identity_qa.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(f"PASS: {len(report['checks'])} route identity/failure checks")


if __name__ == "__main__":
    main()
