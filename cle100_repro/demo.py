"""Inspect two small examples; do not fit states or claim 100-city reproduction."""
import json

import pandas as pd

import config as C
from s2_states import descriptors


def inspect_examples():
    root = C.ROOT / "examples"
    cities = pd.read_csv(root / "cities.csv")
    if len(cities) != 2:
        raise ValueError("The demonstration requires exactly two example cities")
    report = {
        "scope": "example_only", "full_reproduction": False, "state_model_fitted": False,
        "description": "Schema, six descriptors, and frame-ordered state-model inputs only; "
                       "no city normalization, state fitting, or paper estimates are computed.",
        "cities": {},
    }
    for city in cities.itertuples(index=False):
        tables = {folder: pd.read_parquet(root / folder / f"{city.city_dir}.parquet")
                  for folder in ("frames", "substrate", "substrate_skel")}
        fr = tables["frames"].sort_values(["day", "cles_id", "frame_idx"])
        groups = fr.groupby(["day", "cles_id"])
        if groups.ngroups != 10 or not (groups.size() == groups.n_active.first()).all():
            raise ValueError(f"Expected ten complete events for {city.city_dir}")
        keys = set(groups.groups)
        for folder in ("substrate", "substrate_skel"):
            table = tables[folder]
            if len(table) != 10 or set(zip(table.day, table.cles_id)) != keys:
                raise ValueError(f"Mismatched example event keys: {city.city_dir}/{folder}")
        transformed = descriptors(fr, float(city.res_m))
        columns = ["day", "cles_id", "frame_idx", "minute", *C.FEATS]
        report["cities"][city.city_dir] = {
            "events": groups.ngroups, "frames": len(fr),
            "schema": {name: {column: str(dtype) for column, dtype in table.dtypes.items()}
                       for name, table in tables.items()},
            "descriptor_columns": C.FEATS,
            "state_trajectory_input_preview": transformed[columns].head(3).to_dict("records"),
        }
    return report


if __name__ == "__main__":
    print(json.dumps(inspect_examples(), indent=2, allow_nan=False))
