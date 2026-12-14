"""Minimal raw-snapshot IO (self-contained copy so cle/ is standalone)."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path


def load_json(path: Path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def values(payload) -> list:
    if isinstance(payload, dict):
        v = payload.get("value", [])
        return v if isinstance(v, list) else []
    return payload if isinstance(payload, list) else []


def parse_ts(path: Path, payload) -> datetime | None:
    if isinstance(payload, dict):
        c = payload.get("metadata", {}).get("collected_at")
        if c:
            try:
                return datetime.fromisoformat(c)
            except ValueError:
                pass
    try:
        return datetime.strptime(path.stem, "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def date_range(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def iter_files(stream_root: Path, day: date, stride: int = 1):
    day_dir = stream_root / day.isoformat()
    if not day_dir.is_dir():
        return
    files = sorted(p for p in day_dir.glob("*.json") if p.is_file() and not p.name.startswith("_"))
    for i, p in enumerate(files):
        if i % stride == 0:
            yield p
