"""Render frozen plotting inputs using the current manuscript layouts.

Each plot runs in its own Python process to keep the two original matplotlib
style configurations independent. This does not rerun the ZIP pipeline.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=("all", "6", "7"), default="all")
    args = parser.parse_args()
    modules = {"6": "current_fig6.fig7", "7": "current_fig7.fig8"}
    chosen = ("6", "7") if args.figure == "all" else (args.figure,)
    for figure in chosen:
        subprocess.run([sys.executable, "-m", modules[figure]], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
