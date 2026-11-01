"""Verify bundled plotting inputs, preserved functions and reference assembly.

This check does not fetch raw data or claim raw-to-map reconstruction.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    manifest = json.loads((ROOT / "PROVENANCE.json").read_text(encoding="utf-8"))
    for item in manifest["source_files"]:
        path = ROOT / item["published"]
        assert sha256(path) == item["published_sha256"], f"source changed: {item['published']}"
        module = ast.parse(path.read_text(encoding="utf-8"))
        compile(module, item["published"], "exec")
        functions = {node.name: node for node in module.body
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        for name, expected in item.get("unchanged_functions", {}).items():
            got = hashlib.sha256(ast.dump(functions[name], include_attributes=False).encode()).hexdigest()
            assert got == expected, f"preserved function changed: {item['published']}::{name}"
    for item in manifest["released_data"]:
        assert sha256(ROOT / item["path"]) == item["sha256"], item["path"]
    for item in manifest["reference_artwork"]:
        assert sha256(ROOT / item["path"]) == item["sha256"], item["path"]

    value = os.environ.get("PAPER_VISUALS_SIGNATURES")
    signature_status = "required"
    if value:
        path = Path(value).expanduser()
        assert sha256(path) == "8e687fd69789b9eb2246ae15206130f58f2c5ec104392d242130fa22efceaba9", "external signature table differs from frozen input"
        sig = pd.read_csv(path)
        expected = {
            "linear_corridor": (631, 0.093), "radial": (380, 0.107),
            "mixed_chaotic": (541, 0.160), "organic": (5163, 0.184),
            "grid_like": (2226, 0.219),
        }
        assert len(sig) == sig.event_id.nunique() == 8947
        assert int((sig.dominant_substrate_type == "tributary").sum()) == 6
        for key, (count, median) in expected.items():
            values = sig.loc[sig.dominant_substrate_type == key, "alpha"]
            assert len(values) == count, key
            assert round(float(values.median()), 3) == median, key
            assert np.isfinite(values).all(), key
        signature_status = "pass"

    frames = pd.read_csv(ROOT / "data/frame_state_table.csv.gz")
    assert len(frames) == 203
    assert frames.event_id.nunique() == 5
    assert not frames.duplicated(["event_id", "frame_index"]).any()
    assert set(frames.state).issubset({"S0", "S1", "S2", "S3", "S4", "S5"})
    for path in ROOT.rglob("*.py"):
        assert not re.search(r"/(?:Users|Volumes|home)/", path.read_text(encoding="utf-8")), path.name

    montage = ROOT / "generated/v9/fig2_lifecycle_cards.png"
    if montage.exists():
        with Image.open(montage) as got, Image.open(ROOT / "reference/fig2_lifecycle_cards.png") as expected_image:
            assert got.size == expected_image.size == (3849, 3274)
            assert ImageChops.difference(got.convert("RGB"), expected_image.convert("RGB")).getbbox() is None
        print("reference-card montage: pixel-identical")
    else:
        print("reference-card montage: not generated; assembly comparison skipped")
    print("public source/input hashes, preserved functions, exemplar rows, portable paths: PASS")
    print(json.dumps({"status": "pass" if signature_status == "pass" else "partial",
                      "external_full_signatures": signature_status,
                      "environment_variable": "PAPER_VISUALS_SIGNATURES",
                      "full_signatures_included_in_repository": False,
                      "full_event_checks": "verified external input" if value else "not run; external input required"}))
    print("full raw-to-map/card reconstruction: requires external inputs; not claimed by this check")


if __name__ == "__main__":
    main()
