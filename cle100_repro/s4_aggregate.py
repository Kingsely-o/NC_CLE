"""Aggregate coverage, network measurements and state-model diagnostics for Fig. 6.

Withdrawn regression endpoints are not current-paper summary fields. Per-city
optional diagnostic models remain in out/metrics when requested explicitly.
"""
import json

import numpy as np
import pandas as pd

import config as C


SUMMARY_COLUMNS = [
    "city", "status", "lat", "lng", "provider", "res_m", "n_events",
    "n_classified", "n_tributary",
    *[f"n_{name}" for name in C.CLASS_ORDER],
    "alpha_n", "alpha_med", "alpha_q25", "alpha_q75", "alpha_zero",
    "alpha_elig", "k_star", "k_fallback", "eligible_cg", "rank_events",
]


def summarize(table, ncity):
    retained = table[(table.status == "ok") & (table.rank_events <= ncity)]
    counts = retained[[f"n_{name}" for name in C.CLASS_ORDER]].sum()
    return {
        "n_cities": int(len(retained)),
        "n_missing": int((table.status != "ok").sum()),
        "events_total": int(retained.n_events.sum()),
        "classified_events": int(retained.n_classified.sum()),
        "n_with_states": int(retained.k_star.notna().sum()),
        "n_fallback": int(retained.k_fallback.eq(True).sum()),
        "k_counts": {str(int(k)): int(n) for k, n in
                     retained.k_star.value_counts().sort_index().items()},
        "class_share_pooled": (counts / counts.sum()).round(4).to_dict(),
    }


def main():
    rows = []
    for city in pd.read_csv(C.CITIES_CSV).itertuples():
        path = C.OUT / "metrics" / f"{city.city_dir}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing per-city result: {path}")
        result = json.loads(path.read_text())
        alpha = result["alpha"]
        zero = alpha.get("frac_zero")
        if zero is None or not np.isfinite(zero) or alpha["n"] == 0:
            zero = 1.0
        elif alpha["n"] < result["n_events"] and result.get("frac_zero_basis") != "alpha":
            zero = min(zero * result["n_events"] / alpha["n"], 1.0)
        rows.append({
            "city": city.city_dir, "status": "ok", "lat": city.lat, "lng": city.lng,
            "provider": city.provider, "res_m": city.res_m,
            "n_events": result["n_events"], "n_classified": result["n_classified"],
            "n_tributary": result["n_tributary"],
            **{f"n_{name}": int(result["class_counts"].get(name, 0)) for name in C.CLASS_ORDER},
            "alpha_n": alpha["n"], "alpha_med": alpha["median"],
            "alpha_q25": alpha["q25"], "alpha_q75": alpha["q75"], "alpha_zero": zero,
            "alpha_elig": bool(alpha["n"] >= C.ALPHA_MIN_EVENTS and zero <= C.ALPHA_MAX_ZERO
                               and alpha["q75"] > alpha["q25"]
                               and alpha.get("n_distinct", 0) >= C.N_DECILES),
            "k_star": result.get("k_star"), "k_fallback": result.get("k_fallback"),
            "eligible_cg": result["eligible_cg"],
        })
    table = pd.DataFrame(rows)
    table["rank_events"] = table.n_events.rank(ascending=False, method="first").astype(int)
    table[SUMMARY_COLUMNS].to_csv(C.OUT / "cities_summary.csv", index=False)
    summary = summarize(table, C.NCITY)
    (C.OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    (C.OUT / "summary_sets.json").write_text(json.dumps(
        {str(n): summarize(table, n) for n in (100, 90, 80)}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
