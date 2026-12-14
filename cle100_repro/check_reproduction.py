"""Compare a fresh run with the delivered results in reference/.

Tables and JSON: every value, relative tolerance 1e-6 (absolute 1e-9). Fig. 6:
number of differing pixels. Prints a summary and exits 1 on any difference.
Usage: python check_reproduction.py [--numerical-only]
"""

import argparse
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
from matplotlib.image import imread

ROOT = pathlib.Path(__file__).resolve().parent
REF = ROOT / "reference"
REFERENCE_FILES = (
    "cities_summary.csv",
    "fig6d_class_summary.csv",
    "summary.json",
    "supplementary_table6.csv",
)
bad = []


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) or (
        math.isnan(a) and math.isnan(b)
    )


def walk(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                bad.append(
                    f"{path}/{k}: missing in {'new' if k not in a else 'reference'}"
                )
            else:
                walk(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            bad.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]")
    elif (
        isinstance(a, (int, float))
        and isinstance(b, (int, float))
        and not isinstance(a, bool)
    ):
        if not close(float(a), float(b)):
            bad.append(f"{path}: {a} vs {b}")
    elif a != b:
        bad.append(f"{path}: {a!r} vs {b!r}")


def table(new, ref):
    A, B = pd.read_csv(new), pd.read_csv(ref)
    if list(A.columns) != list(B.columns) or len(A) != len(B):
        bad.append(f"{new.name}: shape/columns differ")
        return
    for c in A.columns:
        a, b = A[c], B[c]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            ok = np.isclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True)
        else:
            ok = (a.astype(str) == b.astype(str)).to_numpy()
        if not ok.all():
            bad.append(
                f"{new.relative_to(ROOT)}: column {c} differs in {int((~ok).sum())} rows"
            )


def check_references(numerical_only):
    for name in REFERENCE_FILES:
        if not (REF / "out" / name).is_file():
            bad.append(f"reference/out/{name}: missing baseline")
    if not numerical_only and not (REF / "figs" / "fig6.png").is_file():
        bad.append("reference/figs/fig6.png: missing baseline")


def compare_figure():
    output = ROOT / "figs" / "fig6.png"
    if not output.is_file():
        bad.append("figs/fig6.png: missing")
        return
    a, b = imread(output), imread(REF / "figs" / "fig6.png")
    n = int((np.abs(a - b) > 0).any(-1).sum()) if a.shape == b.shape else -1
    print(
        f"figs/fig6.png: {'identical' if n == 0 else ('size differs' if n < 0 else f'{n} pixels differ')}"
    )
    if n:
        bad.append("figs/fig6.png differs")


def compare_outputs():
    for name in REFERENCE_FILES:
        reference, new = REF / "out" / name, ROOT / "out" / name
        if not new.exists():
            bad.append(f"out/{name}: missing")
            continue
        n0 = len(bad)
        if reference.suffix == ".json":
            walk(
                json.loads(new.read_text()),
                json.loads(reference.read_text()),
                f"out/{name}",
            )
        else:
            table(new, reference)
        print(f"out/{name}: {'identical' if len(bad) == n0 else 'DIFFERS'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--numerical-only",
        action="store_true",
        help="compare tables and JSON only; do not certify PNG equality",
    )
    args = parser.parse_args(argv)
    bad.clear()
    check_references(args.numerical_only)
    if bad:
        print("Reference validation failed:\n  " + "\n  ".join(bad))
        sys.exit(1)
    if args.numerical_only:
        print("PNG comparison not performed (--numerical-only)")
    else:
        compare_figure()
    compare_outputs()
    if bad:
        print(f"\n{len(bad)} differences:\n  " + "\n  ".join(bad[:50]))
    else:
        print(
            "\n"
            + ("NUMERICAL REPRODUCTION PASSED" if args.numerical_only else "REPRODUCED")
        )
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
