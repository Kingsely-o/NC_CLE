"""Reject full study tables and oversized examples in the tracked release."""

from __future__ import annotations

import csv
import fnmatch
import gzip
from pathlib import Path
import subprocess


FORBIDDEN = (
    "singapore/data/state/frame_state_table.csv*",
    "singapore/data/state/frame_features.csv*",
    "singapore/data/state/event_substrate_signatures.csv",
    "singapore/data/onset_windows/*",
    "singapore/reference/dynamics/event_dynamics_table.csv",
    "cle100_repro/data/frames/*",
    "cle100_repro/data/substrate/*",
    "cle100_repro/data/substrate_skel/*",
    "paper_visuals/data/event_substrate_signatures.csv",
    "paper_external_figures/current_fig7/data/fig8a_events.csv",
    "paper_external_figures/legacy_20261101/current_fig7/data/fig8a_events.csv",
)


def inspect_table(path: Path, relative: str) -> tuple[int | None, str | None]:
    """Return the row count and a scope violation, without reading table values out."""
    if any(fnmatch.fnmatchcase(relative, pattern) for pattern in FORBIDDEN):
        return None, f"full-input location is forbidden: {relative}"
    is_example = "examples" in Path(relative).parts
    if path.suffix == ".parquet":
        if not is_example:
            return None, f"Parquet is allowed only under examples/: {relative}"
        import pyarrow.parquet as pq

        rows = pq.ParquetFile(path).metadata.num_rows
    elif relative.endswith((".csv", ".csv.gz", ".tsv", ".tsv.gz")):
        opener = gzip.open if path.suffix == ".gz" else open
        delimiter = "\t" if relative.endswith((".tsv", ".tsv.gz")) else ","
        with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter=delimiter)
            next(reader, None)
            rows = sum(1 for _ in reader)
    else:
        return None, None
    limit = 1000 if is_example else 5000
    if rows > limit:
        return rows, f"table exceeds {limit}-row release budget: {relative} ({rows})"
    return rows, None


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    errors = []
    tables = 0
    for item in tracked.decode().split("\0"):
        if not item:
            continue
        path = root / item
        if not path.is_file():
            continue
        rows, error = inspect_table(path, item)
        tables += rows is not None
        if error:
            errors.append(error)
    for error in errors:
        print(f"FAIL: {error}")
    print(f"Checked {tables} tracked tables; {len(errors)} scope violations.")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
