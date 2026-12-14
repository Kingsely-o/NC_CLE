"""Check current Fig.6 outputs against the supplied numerical / PNG references.

Accepts the same explicit scope flags as cle100_repro/check_reproduction.py.
"""
from pathlib import Path
import subprocess
import sys


def main() -> int:
    checker = (Path(__file__).resolve().parents[1]
               / "cle100_repro" / "check_reproduction.py")
    return subprocess.run([sys.executable, str(checker), *sys.argv[1:]]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
