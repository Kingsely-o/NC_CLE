"""Validate externally supplied full inputs before scheduling scientific analysis."""
import argparse
import hashlib
import json
import pathlib
import sys

import config as C


MANIFEST = C.ROOT / "data" / "full_input_manifest.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inputs(data_root, city=None):
    """Require the frozen input bytes; a small subset is not a full-data substitute."""
    expected = json.loads(MANIFEST.read_text())["files"]
    if city is not None:
        names = ["cities100.csv"] + [
            f"{folder}/{city}.parquet" for folder in ("frames", "substrate", "substrate_skel")
        ]
        if any(name not in expected for name in names):
            raise ValueError(f"Unknown city: {city}")
        expected = {name: expected[name] for name in names}
    missing, changed = [], []
    for name, digest in expected.items():
        path = pathlib.Path(data_root) / name
        if not path.is_file():
            missing.append(name)
        elif sha256(path) != digest:
            changed.append(name)
    if missing or changed:
        detail = []
        if missing:
            detail.append(f"{len(missing)} missing: {', '.join(missing[:3])}")
        if changed:
            detail.append(f"{len(changed)} hash mismatches: {', '.join(changed[:3])}")
        raise ValueError("; ".join(detail))
    return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", help="validate the inputs for one original city")
    parser.add_argument("--city-list", action="store_true", help="print the verified city-list path")
    args = parser.parse_args()
    try:
        count = validate_inputs(C.DATA, args.city)
    except (OSError, ValueError, KeyError) as error:
        print(
            "Full 100-city inputs are not bundled with this public checkout, or do not match "
            "the frozen input manifest.\n"
            "Set CLE100_DATA_ROOT to an externally supplied complete data directory. "
            "Bundled examples are demonstration inputs only; run demo.py for the example.\n"
            f"Input check: {error}", file=sys.stderr,
        )
        return 2
    if args.city_list:
        print(C.CITIES_CSV)
    else:
        print(f"Verified {count} full-analysis input files at {C.DATA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
