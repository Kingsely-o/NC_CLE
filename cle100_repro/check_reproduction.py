"""Compare a fresh run with the delivered results in reference/.
Figures: number of differing pixels. Tables and JSON: every numeric value,
relative tolerance 1e-6 (absolute 1e-9). Prints a summary and exits 1 on any
difference. Usage: python check_reproduction.py [--numerical-only]
[--skip-sensitivity] [--with-k-sensitivity]. Sensitivity outputs are required unless
explicitly skipped. Optional K outputs are compared only when requested.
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
bad = []
REFERENCE_FILES = {
    "out": (
        "COMPARISON.md", "cities_summary.csv", "fig6d_class_summary.csv",
        "summary.json", "summary_sets.json",
    ),
    "out_skel": ("cities_summary.csv", "summary.json", "summary_sets.json"),
}


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9) or (math.isnan(a) and math.isnan(b))


def walk(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                bad.append(f"{path}/{k}: missing in {'new' if k not in a else 'reference'}")
            else:
                walk(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            bad.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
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
            bad.append(f"{new.relative_to(ROOT)}: column {c} differs in {int((~ok).sum())} rows")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numerical-only", action="store_true",
                        help="compare tables, JSON and text only; do not certify PNG equality")
    parser.add_argument("--skip-sensitivity", action="store_true",
                        help="exclude out_skel and COMPARISON.md from this check")
    parser.add_argument("--with-k-sensitivity", action="store_true",
                        help="also validate the optional K comparison outputs")
    args = parser.parse_args(argv)
    bad.clear()
    if not REF.is_dir():
        bad.append("reference/: missing directory")
    for sub, names in REFERENCE_FILES.items():
        if args.skip_sensitivity and sub == "out_skel":
            continue
        if not (REF / sub).is_dir():
            bad.append(f"reference/{sub}/: missing directory")
            continue
        for name in names:
            if args.skip_sensitivity and name == "COMPARISON.md":
                continue
            if not (REF / sub / name).is_file():
                bad.append(f"reference/{sub}/{name}: missing baseline")
    if not args.numerical_only:
        for name in ("fig6.png",):
            if not (REF / "figs" / name).is_file():
                bad.append(f"reference/figs/{name}: missing baseline")
    if bad:
        print("Reference validation failed:\n  " + "\n  ".join(bad))
        sys.exit(1)
    if args.numerical_only:
        print("PNG comparison not performed (--numerical-only)")
    else:
        for f in ("fig6",):
            output_png = ROOT / "figs" / f"{f}.png"
            if not output_png.is_file():
                bad.append(f"figs/{f}.png: missing")
                continue
            a, b = imread(output_png), imread(REF / "figs" / f"{f}.png")
            n = int((np.abs(a - b) > 0).any(-1).sum()) if a.shape == b.shape else -1
            print(f"figs/{f}.png: {'identical' if n == 0 else ('size differs' if n < 0 else f'{n} pixels differ')}")
            if n:
                bad.append(f"figs/{f}.png differs")
    if args.skip_sensitivity:
        print("Sensitivity comparison skipped explicitly (--skip-sensitivity)")
    for sub in ("out", "out_skel"):
        if args.skip_sensitivity and sub == "out_skel":
            continue
        for name in REFERENCE_FILES[sub]:
            p = REF / sub / name
            if args.skip_sensitivity and p.name == "COMPARISON.md":
                continue
            new = ROOT / sub / p.name
            if not new.exists():
                bad.append(f"{sub}/{p.name}: missing")
                continue
            n0 = len(bad)
            if p.suffix == ".json":
                walk(json.loads(new.read_text()), json.loads(p.read_text()), f"{sub}/{p.name}")
            elif p.suffix == ".csv":
                table(new, p)
            elif new.read_text() != p.read_text():
                bad.append(f"{sub}/{p.name}: text differs")
            print(f"{sub}/{p.name}: {'identical' if len(bad) == n0 else 'DIFFERS'}")
    if args.with_k_sensitivity:
        for name in ("K_SENSITIVITY_FACTS.md", "k_sensitivity_facts.json"):
            reference = REF / "diagnostics" / "out" / name
            output = ROOT / "out" / name
            if not reference.is_file() or not output.is_file():
                bad.append(f"optional K sensitivity {name}: missing output/reference")
            elif name.endswith(".json"):
                walk(json.loads(output.read_text()), json.loads(reference.read_text()), name)
            elif output.read_text() != reference.read_text():
                bad.append(f"optional K sensitivity {name}: differs")
        if not args.numerical_only:
            output = ROOT / "figs" / "figS_k_sensitivity.png"
            reference = REF / "diagnostics" / "figs" / output.name
            if not output.is_file() or not reference.is_file():
                bad.append("optional K sensitivity PNG: missing output/reference")
            else:
                a, b = imread(output), imread(reference)
                if a.shape != b.shape or not np.array_equal(a, b):
                    bad.append("optional K sensitivity PNG: differs")
    if bad:
        print(f"\n{len(bad)} differences:\n  " + "\n  ".join(bad[:50]))
    else:
        scope = "NUMERICAL REPRODUCTION PASSED" if args.numerical_only else "REPRODUCED"
        if args.skip_sensitivity:
            scope += " (sensitivity excluded)"
        print(f"\n{scope}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
