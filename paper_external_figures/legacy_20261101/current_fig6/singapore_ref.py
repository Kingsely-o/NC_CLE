"""Portable Singapore snapshot exported from verified local source results."""

import json

from . import config as C

SG = json.loads((C.DATA / "singapore_reference.json").read_text())
