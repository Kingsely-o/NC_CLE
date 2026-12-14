"""Fail-closed numerical acceptance checks for the Singapore reproduction.

Run from the repository root with ``python -m singapore.check_reproduction``.
Analysis outputs are compared recursively at rtol=1e-6, atol=1e-9. The dwell
and transition summary must also agree with Fig. 3's strictly adjacent-frame
calculation and the paper's .068/.029. Also checked: the Fig. 4 plotting
inputs, the Supplementary Fig. 3b K-sensitivity table, the model-order battery
of Supplementary Note 3, and the Singapore reference values that Fig. 6 takes
from cle100_repro/singapore_ref.py.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DYNAMICS_FILES = (
    "current_manuscript.json",
    "event_dynamics_table.csv",
)
FIG4_FILES = ("summary.csv", "composition.csv", "size.csv", "deciles.csv")
SINGAPORE_REF = HERE.parent / "cle100_repro/singapore_ref.py"
CLASS_NAME = {
    "linear_corridor": "Corridor",
    "radial": "Radial",
    "mixed_chaotic": "Mixed",
    "grid_like": "Gridded",
    "organic": "Organic",
}
REF_DECIMALS = 6
RTOL, ATOL = 1e-6, 1e-9


class ReproductionError(AssertionError):
    """A missing, invalid or numerically different reproduction artifact."""


def require_file(path: Path, kind: str) -> None:
    if not path.is_file():
        raise ReproductionError(f"Missing {kind}: {path}")


def check_finite(value, location: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ReproductionError(f"Non-finite number at {location}: {value}")
    if isinstance(value, dict):
        for key, item in value.items():
            check_finite(item, f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            check_finite(item, f"{location}[{index}]")


def load_json(path: Path):
    def reject_constant(value):
        raise ReproductionError(f"Non-finite JSON constant {value} in {path}")

    require_file(path, "file")
    try:
        value = json.loads(path.read_text(), parse_constant=reject_constant)
    except (OSError, json.JSONDecodeError) as error:
        raise ReproductionError(f"Cannot read JSON {path}: {error}") from error
    check_finite(value, str(path))
    return value


def compare_values(
    expected, actual, location: str = "$", *, rtol: float = RTOL, atol: float = ATOL
) -> None:
    """Compare complete JSON structures; bools and labels retain their type."""
    check_finite(expected, location + " reference")
    check_finite(actual, location + " output")
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise ReproductionError(f"Object keys differ at {location}")
        for key in expected:
            compare_values(
                expected[key], actual[key], f"{location}.{key}", rtol=rtol, atol=atol
            )
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ReproductionError(f"Array length/type differs at {location}")
        for index, (left, right) in enumerate(zip(expected, actual)):
            compare_values(left, right, f"{location}[{index}]", rtol=rtol, atol=atol)
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if (
            not isinstance(actual, (int, float))
            or isinstance(actual, bool)
            or not math.isclose(expected, actual, rel_tol=rtol, abs_tol=atol)
        ):
            raise ReproductionError(
                f"Numerical drift at {location}: reference={expected}, output={actual}"
            )
    elif type(actual) is not type(expected) or actual != expected:
        raise ReproductionError(
            f"Value/type differs at {location}: {expected!r} != {actual!r}"
        )


def compare_csv(
    reference: Path,
    output: Path,
    *,
    rtol: float = RTOL,
    atol: float = ATOL,
    output_columns_only: bool = False,
    allow_infinite: bool = False,
) -> None:
    """Compare two CSVs cell by cell, rows matched by event_id when present.

    With output_columns_only, the reference may hold further columns; every
    output column must exist in it and only those columns are compared.
    With allow_infinite, cells reading inf (open-ended bins) must match as text.
    """

    def read(path):
        require_file(path, "CSV")
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames
            rows = list(reader)
        if not columns or not rows or len(set(columns)) != len(columns):
            raise ReproductionError(f"Empty/invalid CSV: {path}")
        if any(None in row or any(v is None for v in row.values()) for row in rows):
            raise ReproductionError(f"Malformed CSV row: {path}")
        if "event_id" in columns:
            keys = [row["event_id"] for row in rows]
            if len(set(keys)) != len(keys):
                raise ReproductionError(f"Duplicate event_id in {path}")
            rows.sort(key=lambda row: row["event_id"])
        return set(columns), rows

    def cell(value, location):
        # Blank CSV cells are missing observations, not floating-point NaNs.
        if value == "":
            return None
        try:
            number = float(value)
        except ValueError:
            return value
        if allow_infinite and math.isinf(number):
            return value
        check_finite(number, location)
        return number

    expected_columns, expected = read(reference)
    actual_columns, actual = read(output)
    if output_columns_only:
        missing = actual_columns - expected_columns
        if missing:
            raise ReproductionError(
                f"Output columns absent from the reference: {sorted(missing)}"
            )
        expected_columns = actual_columns
    if expected_columns != actual_columns or len(expected) != len(actual):
        raise ReproductionError(f"CSV columns/row count differ: {output}")
    for index, (left, right) in enumerate(zip(expected, actual)):
        for column in sorted(expected_columns):
            location = f"{output.name}[{index}].{column}"
            compare_values(
                cell(left[column], location),
                cell(right[column], location),
                location,
                rtol=rtol,
                atol=atol,
            )


def verify_file_hash(path: Path, expected: dict) -> None:
    require_file(path, "full-data input/reference")
    if path.stat().st_size != expected["bytes"]:
        raise ReproductionError(f"Input size differs: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected["sha256"]:
        raise ReproductionError(f"Input SHA256 differs: {path}")


def verify_inputs(manifest_path: Path, *, data_root: Path | None = None) -> dict:
    manifest = load_json(manifest_path)
    files = manifest.get("files", {})
    if not files:
        raise ReproductionError("Input manifest contains no files")
    input_root = (
        Path(data_root) if data_root is not None else manifest_path.parent / "data"
    )
    for relative, expected in files.items():
        verify_file_hash(input_root / relative, expected)
    return manifest


def check_transitions(
    dwell: dict, figure: dict, *, rtol: float, atol: float, manifest: dict | None
) -> None:
    states = [f"S{i}" for i in range(6)]
    growth, recovery = figure["formation_counts"], figure["recovery_counts"]
    for matrix in (growth, recovery):
        if (
            len(matrix) != 6
            or any(len(row) != 6 for row in matrix)
            or any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or value < 0
                for row in matrix
                for value in row
            )
        ):
            raise ReproductionError(
                "Fig3 transition counts are not nonnegative 6x6 counts"
            )
    rows = [
        states[i] for i in range(6) if sum(growth[i]) >= 50 and sum(recovery[i]) >= 50
    ]
    if not rows:
        raise ReproductionError("Fig3 has no source row supported by both phases")
    compare_values(rows, figure["supported_source_states"], "Fig3.supported_rows")
    compare_values(rows, dwell["supported_rows"], "dwell.supported_rows")

    # Independently reconstruct both indices, so rounded displays cannot
    # conceal drift in the figure's full-precision summary.
    def normalise(matrix):
        return [
            [value / sum(row) if sum(row) else 0.0 for value in row] for row in matrix
        ]

    formation_probability, recovery_probability = normalise(growth), normalise(recovery)
    row_indices = [states.index(state) for state in rows]

    def distance(left, right):
        return sum(
            0.5 * sum(abs(a - b) for a, b in zip(left[i], right[i]))
            for i in row_indices
        ) / len(row_indices)

    weights = [sum(row) for row in growth]
    reversed_probability = normalise(
        [
            [
                weights[j] * formation_probability[j][i] / weights[i]
                if weights[i]
                else 0.0
                for j in range(6)
            ]
            for i in range(6)
        ]
    )
    compare_values(
        distance(formation_probability, recovery_probability),
        figure["I_asym"],
        "Fig3.I_asym_from_counts",
        rtol=rtol,
        atol=atol,
    )
    compare_values(
        distance(reversed_probability, recovery_probability),
        figure["empirical_reversal_distance"],
        "Fig3.reversal_from_counts",
        rtol=rtol,
        atol=atol,
    )
    for key, matrix, expected_count in (
        ("formation_transition_count", growth, 308386),
        ("recovery_transition_count", recovery, 290260),
    ):
        compare_values(expected_count, sum(map(sum, matrix)), f"Fig3.{key}")
        compare_values(expected_count, figure[key], f"Fig3.{key}")
    for key, expected in (
        ("I_asym_row_avg_tv", 0.068),
        ("reversal_residual_row_avg_tv", 0.029),
    ):
        compare_values(expected, dwell[key], f"dwell.{key}", rtol=rtol, atol=atol)
    compare_values(
        dwell["I_asym_row_avg_tv"],
        round(figure["I_asym"], 3),
        "dwell/Fig3.I_asym",
        rtol=rtol,
        atol=atol,
    )
    compare_values(
        dwell["reversal_residual_row_avg_tv"],
        round(figure["empirical_reversal_distance"], 3),
        "dwell/Fig3.reversal",
        rtol=rtol,
        atol=atol,
    )
    expected_recovery = {
        state: round(value, 2)
        for state, value in figure["expected_sampling_steps_to_S0"].items()
    }
    compare_values(
        expected_recovery,
        dwell["L_rec_expected_steps_to_S0"],
        "dwell/Fig3.expected_sampling_steps",
        rtol=rtol,
        atol=atol,
    )
    if manifest is not None:
        for key, fact in (
            ("n_events", "events"),
            ("n_frames", "frames"),
            ("n_active_frames", "active_frames"),
        ):
            compare_values(manifest[fact], figure[key], f"Fig3.{key}")


def check_table2(reference: dict, output: dict, *, rtol: float, atol: float) -> None:
    expected_rows = reference["rows"]
    if len(expected_rows) != 5:
        raise ReproductionError("Table2 reference must contain all five classes")
    compare_values(
        reference["common_rows"], output["common_rows"], "Table2.common_rows"
    )
    compare_values(
        [row["class"] for row in expected_rows],
        [row["class"] for row in output["table_rows"]],
        "Table2.row_order",
    )
    actual_rows, canonical_rows = [], []
    for expected in expected_rows:
        klass = expected["class"]
        row = output["assembly"][klass]
        compare_values(
            len(row["supported_rows"]),
            row["n_supported_rows"],
            f"Table2.{klass}.supported_row_count",
        )
        compare_values(
            row["I_common_rows"] - row["null_mean"],
            row["I_common_minus_null"],
            f"Table2.{klass}.adjustment",
            rtol=rtol,
            atol=atol,
        )
        compare_values(200, row["n_null_draws"], f"Table2.{klass}.null_draws")
        paths = {}
        for name, key in (("formation_pathway", "rise"), ("recovery_pathway", "fall")):
            edges = row[key]
            paths[name] = [edges[0][0]] + [edge[1] for edge in edges] if edges else []
        actual_rows.append(
            {
                "class": klass,
                **paths,
                "n_supported_rows": row["n_supported_rows"],
                "n_transitions": row["n_transitions"],
                "I_class_supported": f"{row['I_All']:.3f}",
                "ci95": [f"{value:.3f}" for value in row["I_CI95"]],
                "I_common_rows": f"{row['I_common_rows']:.3f}",
                # Main Table 2 displayed the archived four-decimal null adjustment.
                "I_common_minus_null": f"{round(row['I_common_minus_null'], 4):+.3f}",
            }
        )
        canonical_rows.append(
            {
                "class": klass,
                "label": {
                    "linear_corridor": "Corridor",
                    "radial": "Radial",
                    "mixed_chaotic": "Mixed",
                    "organic": "Organic",
                    "grid_like": "Gridded",
                }[klass],
                **paths,
                "supported_rows": row["supported_rows"],
                "n_supported_rows": row["n_supported_rows"],
                "n_transitions": row["n_transitions"],
                "I_class_supported": row["I_All"],
                "ci95_lower": row["I_CI95"][0],
                "ci95_upper": row["I_CI95"][1],
                "I_common_rows": row["I_common_rows"],
                "permutation_baseline": row["null_mean"],
                "I_common_minus_null": row["I_common_minus_null"],
                "I_common_minus_null_display": actual_rows[-1]["I_common_minus_null"],
            }
        )
    compare_values(expected_rows, actual_rows, "Table2.display", rtol=rtol, atol=atol)
    compare_values(
        canonical_rows, output["table_rows"], "Table2.table_rows", rtol=rtol, atol=atol
    )


def check_table2_csv(table: dict, path: Path, *, rtol: float, atol: float) -> None:
    """Check every exported cell against the already-validated JSON rows."""
    require_file(path, "output")
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        columns, rows = reader.fieldnames, list(reader)
    expected_rows = table["table_rows"]
    if (
        not columns
        or len(set(columns)) != len(columns)
        or set(columns) != set(expected_rows[0])
        or len(rows) != len(expected_rows)
    ):
        raise ReproductionError("Table2.CSV columns/row count differ")
    for index, (expected, actual) in enumerate(zip(expected_rows, rows)):
        if None in actual or any(value is None for value in actual.values()):
            raise ReproductionError(f"Table2.CSV malformed row {index}")
        for key, value in expected.items():
            cell = actual[key]
            if isinstance(value, list):
                value = (", " if key == "supported_rows" else " -> ").join(value)
            elif isinstance(value, (int, float)):
                try:
                    cell = float(cell)
                except ValueError as error:
                    raise ReproductionError(
                        f"Table2.CSV invalid number at {index}.{key}"
                    ) from error
            compare_values(
                value, cell, f"Table2.CSV[{index}].{key}", rtol=rtol, atol=atol
            )


def check_singapore_reference(data_root: Path) -> None:
    """The Singapore values of Fig. 6 must follow from the Singapore tables."""
    import pandas as pd

    spec = importlib.util.spec_from_file_location("singapore_ref", SINGAPORE_REF)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    state = Path(data_root) / "state"
    signatures = pd.read_csv(
        state / "event_substrate_signatures.csv",
        usecols=["event_id", "dominant_substrate_type", "alpha"],
    )
    five = signatures[signatures["dominant_substrate_type"] != "tributary"]
    counts = {
        CLASS_NAME[k]: int(v)
        for k, v in five["dominant_substrate_type"].value_counts().items()
    }
    if counts != module.CLASS_COUNTS:
        raise ReproductionError(
            f"singapore_ref class counts {module.CLASS_COUNTS} != {counts}"
        )
    catalog = pd.read_csv(state / "state_catalog.csv")
    k_star = int((catalog["state"] != "S0").sum())
    if k_star != module.SG["k_star"]:
        raise ReproductionError(
            f"singapore_ref k_star {module.SG['k_star']} != {k_star}"
        )
    observed = (
        five["alpha"].median(),
        five["alpha"].quantile(0.25),
        five["alpha"].quantile(0.75),
    )
    stored = (module.SG["alpha_median"], *module.SG["alpha_iqr"])
    if [round(float(v), REF_DECIMALS) for v in observed] != list(stored):
        raise ReproductionError(f"singapore_ref meshedness {stored} != {observed}")


def check_model_order(
    reference_dir: Path, output_dir: Path, *, rtol: float, atol: float
) -> list[str]:
    compare_csv(
        reference_dir / "model_order/k_sensitivity.csv",
        output_dir / "model_order/k_sensitivity.csv",
        rtol=rtol,
        atol=atol,
    )
    battery = output_dir / "model_order/model_order_battery.json"
    require_file(battery, "output")
    compare_values(
        load_json(reference_dir / "model_order/model_order_battery.json"),
        load_json(battery),
        "model_order_battery",
        rtol=rtol,
        atol=atol,
    )
    return ["model_order/k_sensitivity.csv", "model_order/model_order_battery.json"]


def check_fig4_inputs(output_dir: Path, *, rtol: float, atol: float) -> list[str]:
    plotted = HERE.parent / "paper_figures/data/fig4"
    for name in FIG4_FILES:
        compare_csv(
            plotted / name,
            output_dir / "figures/fig4" / name,
            rtol=rtol,
            atol=atol,
            allow_infinite=True,
        )
    return [f"figures/fig4/{name}" for name in FIG4_FILES]


def check_reproduction(
    *,
    reference_dir: Path = HERE / "reference",
    output_dir: Path = HERE / "output",
    figure_output_dir: Path = HERE.parent / "paper_figures/output",
    manifest_path: Path | None = None,
    data_root: Path | None = None,
    event_reference: Path | None = None,
    rtol: float = RTOL,
    atol: float = ATOL,
) -> dict:
    if any(not math.isfinite(value) or value < 0 for value in (rtol, atol)):
        raise ReproductionError("Tolerances must be finite and nonnegative")
    reference_dir, output_dir = Path(reference_dir), Path(output_dir)
    manifest = (
        verify_inputs(Path(manifest_path), data_root=data_root)
        if manifest_path is not None
        else None
    )
    event_reference = (
        Path(event_reference)
        if event_reference is not None
        else reference_dir / "dynamics/event_dynamics_table.csv"
    )
    # An explicit inventory prevents archived matching/model reports from
    # silently becoming requirements of the current descriptive manuscript.
    names = DYNAMICS_FILES
    for name in names:
        reference = (
            event_reference
            if name == "event_dynamics_table.csv"
            else reference_dir / "dynamics" / name
        )
        require_file(
            reference, "reference (event CSV is supplied with --event-reference)"
        )
    if manifest is not None and "external_event_reference" in manifest:
        verify_file_hash(event_reference, manifest["external_event_reference"])
    require_file(reference_dir / "downstream/dwell_asymmetry.json", "reference")
    require_file(reference_dir / "table2_display.json", "reference")
    checked = []
    for name in names:
        reference = (
            event_reference
            if name == "event_dynamics_table.csv"
            else reference_dir / "dynamics" / name
        )
        output = output_dir / "dynamics" / name
        require_file(output, "output")
        if name.endswith(".csv"):
            # The separately supplied event reference also carries columns
            # of analyses that are not part of the manuscript.
            compare_csv(
                reference, output, rtol=rtol, atol=atol, output_columns_only=True
            )
        else:
            compare_values(
                load_json(reference), load_json(output), name, rtol=rtol, atol=atol
            )
        checked.append(f"dynamics/{name}")
    dwell_path = output_dir / "downstream/dwell_asymmetry.json"
    require_file(dwell_path, "output")
    reference_dwell = load_json(reference_dir / "downstream/dwell_asymmetry.json")
    dwell = load_json(dwell_path)
    compare_values(reference_dwell, dwell, "dwell_asymmetry", rtol=rtol, atol=atol)
    figure_path = Path(figure_output_dir) / "fig3_transition_summary.json"
    require_file(figure_path, "figure output")
    check_transitions(
        dwell, load_json(figure_path), rtol=rtol, atol=atol, manifest=manifest
    )
    table_path = output_dir / "figures/table2_irreversibility.json"
    require_file(table_path, "output")
    table = load_json(table_path)
    check_table2(
        load_json(reference_dir / "table2_display.json"), table, rtol=rtol, atol=atol
    )
    check_table2_csv(table, table_path.with_suffix(".csv"), rtol=rtol, atol=atol)
    checked += [
        "downstream/dwell_asymmetry.json",
        "figures/table2_irreversibility.json",
        "figures/table2_irreversibility.csv",
        str(figure_path),
    ]
    checked += check_fig4_inputs(output_dir, rtol=rtol, atol=atol)
    checked += check_model_order(reference_dir, output_dir, rtol=rtol, atol=atol)
    if data_root is not None:
        check_singapore_reference(data_root)
        checked.append("cle100_repro/singapore_ref.py")
    return {
        "passed": True,
        "rtol": rtol,
        "atol": atol,
        "checked_outputs": checked,
        "verified_input_hashes": len(manifest["files"]) if manifest else 0,
        "event_reference": str(event_reference),
        "dwell_reference_scope": "whole summary against the reference; "
        "transition fields also against the Fig. 3 "
        "counts and the values 0.068 and 0.029",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument("--reference-dir", type=Path, default=HERE / "reference")
    parser.add_argument(
        "--figure-output-dir", type=Path, default=HERE.parent / "paper_figures/output"
    )
    parser.add_argument("--manifest", type=Path, default=HERE / "data_manifest.json")
    parser.add_argument(
        "--verify-inputs-only",
        action="store_true",
        help="Verify every full-input hash without running analysis or validating outputs",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("SINGAPORE_DATA_ROOT", HERE / "data")),
        help="Separately supplied full data folder containing state/ and onset_windows/",
    )
    parser.add_argument(
        "--event-reference",
        type=Path,
        default=(
            Path(os.environ["SINGAPORE_EVENT_REFERENCE"])
            if os.environ.get("SINGAPORE_EVENT_REFERENCE")
            else None
        ),
        help="Separately supplied full event_dynamics_table.csv numerical reference",
    )
    args = parser.parse_args(argv)
    try:
        if args.verify_inputs_only:
            manifest = verify_inputs(args.manifest, data_root=args.data_root)
            report = {
                "passed": True,
                "scope": "full-input hashes only; no output acceptance",
                "verified_input_hashes": len(manifest["files"]),
            }
        else:
            report = check_reproduction(
                reference_dir=args.reference_dir,
                output_dir=args.output_dir,
                figure_output_dir=args.figure_output_dir,
                manifest_path=args.manifest,
                data_root=args.data_root,
                event_reference=args.event_reference,
            )
    except (ReproductionError, KeyError, TypeError, ValueError, OSError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
