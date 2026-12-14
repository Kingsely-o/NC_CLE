"""Verify public aggregates and optionally the external full Fig. 7 event input."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def function_hashes(path: Path) -> dict[str, str]:
    tree = ast.parse(path.read_text())
    return {
        node.name: hashlib.sha256(
            ast.dump(node, include_attributes=False).encode()
        ).hexdigest()
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def event_checks() -> dict:
    value = os.environ.get("PAPER_FIG7_EVENTS")
    if not value:
        return {"status": "required", "environment_variable": "PAPER_FIG7_EVENTS",
                "included_in_repository": False, "expected_rows": 76894,
                "reason": "Full-event hash and numerical checks were not run without the external input."}
    path = Path(value).expanduser()
    expected_sha = "249fdd5908812db46bd91380f518cda2b525c0a83ea0a704ddb452d1846252ae"
    assert sha256(path) == expected_sha, "external Fig. 7 input differs from the frozen complete table"
    events = pd.read_csv(path)
    assert list(events.columns) == ["alpha", "I", "base"]
    assert len(events) == 76894 and not events.isna().any().any()
    assert np.isfinite(events.to_numpy()).all()
    assert events.ge(0).all().all() and events.le(1).all().all()
    positions = events[["alpha", "I"]].round(6).drop_duplicates()
    assert len(positions) == 31509
    assert int(events.alpha.eq(0).sum()) == 18757
    edges = np.unique(np.quantile(events.loc[events.alpha > 0, "alpha"], np.linspace(0, 1, 20)))
    bins = np.where(events.alpha.eq(0), -1,
                    np.clip(np.searchsorted(edges, events.alpha, "right") - 1, 0, len(edges) - 2))
    groups = events.groupby(bins)
    means = groups[["I", "base"]].mean()
    assert len(means) == 20 and groups.size().sum() == len(events)
    assert means.I.gt(means.base).all()
    return {"status": "pass", "included_in_repository": False,
            "sha256": expected_sha, "events": len(events), "distinct_positions": len(positions),
            "alpha_zero_events": 18757, "bins": len(means), "all_bin_means_exceed_baseline": True}


def numeric_checks() -> dict:
    six = pd.read_csv(ROOT / "current_fig6/data/cities_summary.csv")
    seven = pd.read_csv(ROOT / "current_fig7/data/cities_summary.csv")
    six = six[(six.status == "ok") & (six.rank_events <= 100)].reset_index(drop=True)
    seven = seven[(seven.status == "ok") & (seven.rank_events <= 100)].reset_index(drop=True)
    assert len(six) == len(seven) == 100
    pd.testing.assert_frame_equal(six[seven.columns], seven)
    assert six.city.is_unique and six.rank_events.is_unique
    assert ((six.alpha_q25 <= six.alpha_med) & (six.alpha_med <= six.alpha_q75)).all()
    assert int(six.n_events.sum()) == 100737
    classes = ["Corridor", "Radial", "Tributary", "Mixed", "Gridded", "Organic"]
    assert int(six[[f"n_{c}" for c in classes]].sum().sum()) == 100727
    assert int(six.k_star.notna().sum()) == 97
    assert int(six.k_fallback.eq(True).sum()) == 16
    eligible = seven[seven.k_star.notna() & seven.eligible_cg.eq(True)]
    assert len(eligible) == 62

    by_k = pd.read_csv(ROOT / "current_fig7/data/fig8b_by_K.csv")
    assert len(by_k) == 372 and by_k.city.nunique() == 62
    assert set(by_k.city) == set(eligible.city)
    assert set(by_k.K) == set(range(3, 9))
    assert not by_k.duplicated(["city", "K"]).any()
    assert by_k.groupby("city").size().eq(6).all()
    categories = {}
    for key, flag, null, expected in (
        ("Q", "div_ok", 1, {"expected": 102, "opposite": 9, "uncertain": 261, "NA": 0}),
        ("delta", "phase_ok", 0, {"expected": 10, "opposite": 14, "uncertain": 342, "NA": 6}),
    ):
        valid = by_k[by_k[flag].eq(True)]
        assert valid[[key, f"{key}_lo", f"{key}_hi"]].notna().all().all()
        assert valid[f"{key}_lo"].le(valid[key]).all()
        assert valid[key].le(valid[f"{key}_hi"]).all()
        counts = {
            "expected": int(valid[f"{key}_lo"].gt(null).sum()),
            "opposite": int(valid[f"{key}_hi"].lt(null).sum()),
            "uncertain": int((valid[f"{key}_lo"].le(null) & valid[f"{key}_hi"].ge(null)).sum()),
            "NA": len(by_k) - len(valid),
        }
        assert counts == expected
        categories[key] = counts

    sg = json.loads((ROOT / "current_fig6/data/singapore_reference.json").read_text())
    assert sg["n_events"] == 8947 and sg["n_classified"] == 8941
    assert sg["n_tributary_excluded"] == 6
    assert sum(sg["class_count"].values()) == sg["n_classified"]
    assert abs(sum(sg["class_share"].values()) - 1) < 1e-12
    return {
        "cities": len(six), "all_city_events": int(six.n_events.sum()),
        "classified_events": 100727, "local_state_models": 97,
        "fallback_models": 16, "eligible_comparison_cities": len(eligible),
        "external_full_events": event_checks(), "ci_categories": categories,
        "singapore_events": sg["n_events"], "singapore_classified": sg["n_classified"],
    }


def main() -> None:
    manifest = json.loads((ROOT / "CURRENT_ARTWORK_PROVENANCE.json").read_text())
    for entry in manifest["release_files"]:
        assert sha256(ROOT / entry["path"]) == entry["sha256"], entry["path"]
    preserved = 0
    for entry in manifest["original_functions"]:
        actual = function_hashes(ROOT / entry["published_file"])[entry["name"]]
        assert actual == entry["published_ast_sha256"], entry
        if entry["preserved"]:
            assert actual == entry["original_ast_sha256"], entry
            preserved += 1
    result = numeric_checks()
    status = "pass" if result["external_full_events"]["status"] == "pass" else "partial"
    print(json.dumps({"status": status, "bundled_aggregate_hashes": "pass",
                      "scope": "Plotting-input integrity only; full Fig. 7 requires its external event table.",
                      "release_files": len(manifest["release_files"]),
                      "unchanged_original_functions": preserved, "numeric_checks": result}, indent=2))


if __name__ == "__main__":
    main()
