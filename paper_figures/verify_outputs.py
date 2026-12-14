"""Check the aggregate Fig. 4 example, or full outputs with external Singapore data."""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from verify_route_identity import run_checks as route_identity_checks
from helpers.singapore_input import require_full_state_table

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"


def ast_payload(value):
    """Represent the shared AST fields consistently across Python versions."""
    if isinstance(value, ast.AST):
        return {
            "type": type(value).__name__,
            "fields": {name: ast_payload(item)
                       for name, item in ast.iter_fields(value)
                       if name != "type_params"},
        }
    if isinstance(value, list):
        return [ast_payload(item) for item in value]
    return value


def function_digest(path: Path, name: str) -> str:
    """Hash a retained function independently of its explanatory docstring."""
    functions = {
        node.name: node for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef)
    }
    node = copy.deepcopy(functions[name])
    if (node.body and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)):
        node.body.pop(0)
    payload = json.dumps(ast_payload(node), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_fig4() -> None:
    fig4 = json.loads((OUT / "fig4_numeric_qa.json").read_text())
    if not fig4["passed"]:
        raise AssertionError("Fig. 4 numeric checks failed")
    for name, expected in fig4["inputs"].items():
        actual = hashlib.sha256((HERE / "data/fig4" / name).read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"Fig. 4 QA input changed: {name}")
    for extension in ("pdf", "png", "svg"):
        if not (OUT / f"fig4_network_configuration.{extension}").is_file():
            raise AssertionError(f"Missing Fig. 4 output: {extension}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fig4-only", action="store_true",
                        help="Verify only the bundled aggregate-data example")
    args = parser.parse_args()
    if not args.fig4_only:
        require_full_state_table()
    manifest = json.loads((HERE / "data/provenance.json").read_text())
    bundled = manifest["inputs"] if not args.fig4_only else {
        key: value for key, value in manifest["inputs"].items()
        if key.startswith("data/fig4/")
    }
    source_helpers = {} if args.fig4_only else manifest["source_helpers"]
    for relative, expected in {
        **bundled, **source_helpers
    }.items():
        actual = hashlib.sha256((HERE / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"Frozen input/helper changed: {relative}")
    retained = {} if args.fig4_only else manifest["unchanged_function_ast_sha256"]
    for key, expected in retained.items():
        relative, name = key.split(":")
        if function_digest(HERE / relative, name) != expected:
            raise AssertionError(f"Retained function changed: {key}")
    adapted = {} if args.fig4_only else manifest["adapted_function_ast_sha256"]
    for key, record in adapted.items():
        relative, name = key.split(":")
        if function_digest(HERE / relative, name) != record["published"]:
            raise AssertionError(f"Adapted function changed: {key}")
    verify_fig4()
    if args.fig4_only:
        report = {
            "passed": True, "scope": "fig4_aggregate_example_only",
            "external_inputs_required": False,
            "checks": ["four bundled Fig. 4 input hashes",
                       "Fig. 4 all plotted values and intervals", "Fig. 4 output files"],
            "absolute_tolerance": 1e-12,
        }
        (OUT / "fig4_verification.json").write_text(json.dumps(report, indent=2) + "\n")
        print("PASS: Fig. 4 aggregate example; full Singapore inputs were not required")
        return

    fig3 = json.loads((OUT / "fig3_transition_summary.json").read_text())
    expected_totals = {
        "n_events": 8947, "n_frames": 619197, "n_active_frames": 337899,
        "formation_transition_count": 308386,
        "recovery_transition_count": 290260,
    }
    for key, expected in expected_totals.items():
        if fig3[key] != expected:
            raise AssertionError(f"Fig. 3 {key}: {fig3[key]} != {expected}")
    if round(fig3["I_asym"], 3) != 0.068:
        raise AssertionError("Fig. 3 phase-dependence index differs")
    if round(fig3["empirical_reversal_distance"], 3) != 0.029:
        raise AssertionError("Fig. 3 empirical-reversal distance differs")
    shuffle = json.loads((OUT / "fig3_dwell_shuffle_stats.json").read_text())
    reference = json.loads((HERE / "data/fig3_shuffle_reference.json").read_text())
    if shuffle != reference:
        raise AssertionError("Fig. 3 shuffle summary differs from frozen reference")

    actual_routes = pd.read_csv(OUT / "fig5_routing.csv")
    expected_routes = pd.read_csv(HERE / "data/fig5_routing_reference.csv")
    pd.testing.assert_frame_equal(actual_routes, expected_routes,
                                  check_exact=False, rtol=0, atol=1e-12)
    cells = json.loads((OUT / "fig5_cell_summary.json").read_text())
    reference_cells = json.loads((HERE / "data/fig5_cell_reference.json").read_text())
    if len(cells) != 20:
        raise AssertionError("Fig. 5 must contain 20 class/regime cells")
    for key, cell in cells.items():
        total = sum(cell["occupancy"][f"S{i}"] for i in range(1, 6))
        np.testing.assert_allclose(total, 1.0, rtol=0, atol=1e-12,
                                   err_msg=f"Fig. 5 active occupancy: {key}")
        old = reference_cells[key]
        saved_precision = {
            "n": cell["n_events"],
            "peak_km": round(cell["median_peak_length_km"], 2),
            "p_exit": round(cell["direct_exit_probability"], 3),
            "occupancy": {s: round(p, 4) for s, p in cell["occupancy"].items()},
            "rise": [[f, t, round(p, 4)] for f, t, p in cell["formation_pathway"]],
            "fall": [[f, t, round(p, 4)] for f, t, p in cell["recovery_pathway"]],
        }
        if saved_precision != old:
            raise AssertionError(f"Fig. 5 scientific cell differs: {key}")
    recomputed = OUT / "fig5_cell_summary_recomputed.json"
    if recomputed.is_file():
        if cells != json.loads(recomputed.read_text()):
            raise AssertionError("Fig. 5 scientific values changed with routing mode")
    identity_report = route_identity_checks()
    (OUT / "fig5_route_identity_qa.json").write_text(
        json.dumps(identity_report, indent=2) + "\n")

    for stem in ("fig3_state_dynamics", "fig4_network_configuration",
                 "fig5_regime_pathways"):
        for extension in ("pdf", "png"):
            if not (OUT / f"{stem}.{extension}").is_file():
                raise AssertionError(f"Missing output: {stem}.{extension}")
    report = {
        "passed": True,
        "scope": "full_manuscript_figures_with_external_input",
        "external_inputs_required": True,
        "external_input_sha256": manifest["external_inputs"]["singapore_frame_state_table"]["sha256"],
        "checks": ["frozen input hashes", "retained source functions",
                   "Fig. 3 corpus and transition totals", "Fig. 3 shuffle summary",
                   "Fig. 4 all plotted values and intervals",
                   "Fig. 5 routing reference", "Fig. 5 active-frame occupancy",
                   "Fig. 5 independent scientific cell reference",
                   "Fig. 5 route identity/failure cases",
                   "all expected figure files"],
        "routing_edges": len(actual_routes),
        "fig5_cells": len(cells),
        "absolute_tolerance": 1e-12,
    }
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PASS: current manuscript Figs. 3–5 numeric/source/routing checks")


if __name__ == "__main__":
    main()
