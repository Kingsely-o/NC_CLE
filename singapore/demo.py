"""Describe ten packaged events without estimating the paper's statistics."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLASSES = {"linear_corridor", "radial", "mixed_chaotic", "organic", "grid_like"}


def read_rows(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def describe_example(example_dir: Path = HERE / "examples") -> dict:
    """Return per-event measurements on the complete packaged frame rows."""
    example_dir = Path(example_dir)
    manifest = json.loads((example_dir / "manifest.json").read_text())
    for relative, expected in manifest["files"].items():
        path = example_dir / relative
        content = path.read_bytes()
        if (len(content) != expected["bytes"]
                or hashlib.sha256(content).hexdigest() != expected["sha256"]):
            raise ValueError(f"Example input differs from manifest: {relative}")
    signatures = read_rows(example_dir / "event_substrate_signatures.csv")
    by_event = {row["event_id"]: row for row in signatures}
    frames = defaultdict(list)
    seen = set()
    for row in read_rows(example_dir / "frame_state_table.csv.gz"):
        key = (row["event_id"], int(row["frame_index"]))
        if key in seen:
            raise ValueError(f"Duplicate example frame: {key}")
        seen.add(key)
        frames[row["event_id"]].append(row)
    expected = {event["event_id"]: event for event in manifest["events"]}
    if len(by_event) != 10 or len(signatures) != 10:
        raise ValueError("Example must contain exactly ten matched complete events")
    if set(by_event) != set(frames) or set(frames) != set(expected):
        raise ValueError("Example event IDs disagree")
    events = []
    for event_id, signature in by_event.items():
        rows = frames[event_id]
        active = [row for row in rows if float(row["A"]) > 0]
        if (len(rows) != expected[event_id]["n_frames"]
                or len(active) != expected[event_id]["n_active_frames"] or not active):
            raise ValueError(f"Incomplete example event: {event_id}")
        klass = signature["dominant_substrate_type"]
        if any(row["dominant_substrate_type"] != klass for row in rows):
            raise ValueError(f"Inconsistent example class: {event_id}")
        events.append({
            "event_id": event_id, "class": klass,
            "n_frames": len(rows), "n_active_frames": len(active),
            "alpha": float(signature["alpha"]),
            "peak_cov_km": float(signature["peak_cov_km"]),
            "dominance_share": sum(float(row["Rmax"]) >= 0.8 for row in active) / len(active),
            "distinct_active_states": len({row["state"] for row in active}),
        })
    class_counts = dict(Counter(event["class"] for event in events))
    if set(class_counts) != CLASSES or set(class_counts.values()) != {2}:
        raise ValueError("Example requires two events in each of the five classes")
    n_frames = sum(len(rows) for rows in frames.values())
    if (manifest["n_events"] != len(events) or manifest["n_frames"] != n_frames
            or manifest["n_active_frames"] != sum(event["n_active_frames"] for event in events)
            or manifest["class_counts"] != class_counts):
        raise ValueError("Example manifest totals disagree with the event rows")
    onset_path = example_dir / "onset_window_signatures.csv"
    if onset_path.exists() and {row["event_id"] for row in read_rows(onset_path)} != set(by_event):
        raise ValueError("Example onset-window IDs disagree")
    return {
        "scope": "ten-event descriptive example; not full-paper reproduction",
        "n_events": len(events), "n_frames": n_frames,
        "class_counts": class_counts, "events": events,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example-dir", type=Path, default=HERE / "examples")
    args = parser.parse_args(argv)
    print(json.dumps(describe_example(args.example_dir), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
