"""Resolve explicitly supplied full Singapore data; never fall back to examples."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ENVIRONMENT_VARIABLE = "SINGAPORE_DATA_ROOT"
STATE_TABLE = Path("state/frame_state_table.csv.gz")


def resolve_state_table() -> Path:
    configured = os.environ.get(ENVIRONMENT_VARIABLE, "").strip()
    if not configured:
        raise FileNotFoundError(
            "Full Singapore input is not bundled. Set SINGAPORE_DATA_ROOT to an "
            "external data directory containing state/frame_state_table.csv.gz. "
            "Small examples cannot reproduce manuscript Figs. 3 and 5.")
    path = Path(configured).expanduser().resolve() / STATE_TABLE
    if not path.is_file():
        raise FileNotFoundError(
            "Full Singapore input is not bundled and the explicitly configured "
            f"SINGAPORE_DATA_ROOT has no {STATE_TABLE.as_posix()}: {path}")
    return path


def require_full_state_table(expected_sha256: str | None = None) -> Path:
    path = resolve_state_table()
    if expected_sha256 is None:
        manifest = json.loads((HERE / "data/provenance.json").read_text())
        expected_sha256 = manifest["external_inputs"]["singapore_frame_state_table"]["sha256"]
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(
            "The supplied file does not match the full Singapore input used by "
            "the manuscript. Small examples or altered tables cannot reproduce "
            "Figs. 3 and 5; provide the matching full table via SINGAPORE_DATA_ROOT.")
    return path
