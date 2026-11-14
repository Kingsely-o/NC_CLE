"""Render current Main Fig.6 from freshly computed full external-city outputs.

The historical November 1 renderers are under legacy_20261101/.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=("all", "6"), default="6",
                        help="The current external-city figure is Main Fig.6")
    parser.parse_args(argv)
    pipeline = ROOT / "cle100_repro"
    environment = dict(os.environ)
    for name in ("CLE100_VARIANT", "CLE100_NCITY", "FIG78_VARIANT", "FIG78_NCITY"):
        environment.pop(name, None)
    result = subprocess.run([sys.executable, "data_requirements.py"], cwd=pipeline,
                            env=environment)
    if result.returncode:
        return result.returncode
    return subprocess.run([sys.executable, "fig6.py"], cwd=pipeline,
                          env=environment).returncode


if __name__ == "__main__":
    raise SystemExit(main())
