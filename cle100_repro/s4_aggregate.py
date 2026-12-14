"""S4 - aggregate the per-city results for Fig. 6, the 100-city Results text and
Supplementary Table 6.

Outputs:
  out/cities_summary.csv         one row per city (Fig. 6a-c)
  out/summary.json               pooled counts, class shares, K counts and the
                                 city-level summaries quoted in Results
  out/supplementary_table6.csv   the city inventory of Supplementary Table 6
Usage: python s4_aggregate.py
"""

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import config as C

SUMMARY_COLUMNS = [
    "city",
    "lat",
    "lng",
    "provider",
    "res_m",
    "n_events",
    "n_classified",
    "n_tributary",
    *[f"n_{name}" for name in C.CLASS_ORDER],
    "alpha_n",
    "alpha_med",
    "alpha_q25",
    "alpha_q75",
    "alpha_zero",
    "k_star",
    "k_fallback",
]
GROUP_CLASSES = ["Corridor", "Tributary", "Gridded", "Organic"]
REGION_ORDER = [
    "Africa",
    "East Asia",
    "Europe",
    "Latin America",
    "Middle East",
    "North America",
    "Oceania",
    "South Asia",
    "Southeast Asia",
]


def city_row(city, result):
    alpha = result["alpha"]
    zero = alpha.get("frac_zero")
    if alpha["n"] == 0 or zero is None or not np.isfinite(zero):
        zero = 1.0
    return {
        "city": city.city_dir,
        "lat": city.lat,
        "lng": city.lng,
        "provider": city.provider,
        "res_m": city.res_m,
        "n_events": result["n_events"],
        "n_classified": result["n_classified"],
        "n_tributary": result["n_tributary"],
        **{
            f"n_{name}": int(result["class_counts"].get(name, 0))
            for name in C.CLASS_ORDER
        },
        "alpha_n": alpha["n"],
        "alpha_med": alpha["median"],
        "alpha_q25": alpha["q25"],
        "alpha_q75": alpha["q75"],
        "alpha_zero": zero,
        "k_star": result.get("k_star"),
        "k_fallback": result.get("k_fallback"),
    }


def class_shares(table):
    """City-level shares of classified events, one column per class."""
    counts = table[[f"n_{name}" for name in C.CLASS_ORDER]].to_numpy(float)
    shares = counts / table.n_classified.to_numpy(float)[:, None]
    return pd.DataFrame(shares, columns=C.CLASS_ORDER, index=table.index)


def group_means(shares, mask):
    return {name: float(shares.loc[mask, name].mean()) for name in GROUP_CLASSES}


def results_text(table):
    """City-level summaries quoted in the Results paragraph on the 100 cities."""
    shares = class_shares(table)
    median = table.alpha_med
    zero = median.eq(0)
    high = median >= C.HIGH_MESHEDNESS
    closed = shares.Gridded + shares.Organic
    return {
        "events_per_city": [int(table.n_events.min()), int(table.n_events.max())],
        "gridded_share_range": [
            float(shares.Gridded.min()),
            float(shares.Gridded.max()),
        ],
        "corridor_share_range": [
            float(shares.Corridor.min()),
            float(shares.Corridor.max()),
        ],
        "city_median_alpha_range": [float(median.min()), float(median.max())],
        "n_zero_median_cities": int(zero.sum()),
        "zero_median_group_shares": group_means(shares, zero),
        "high_meshedness_threshold": C.HIGH_MESHEDNESS,
        "n_high_meshedness_cities": int(high.sum()),
        "high_meshedness_group_shares": group_means(shares, high),
        "spearman_median_alpha_corridor_share": float(
            median.corr(shares.Corridor, method="spearman")
        ),
        "spearman_median_alpha_gridded_organic_share": float(
            median.corr(closed, method="spearman")
        ),
        "weights": "each city counts once",
    }


def summarize(table):
    counts = table[[f"n_{name}" for name in C.CLASS_ORDER]].sum()
    return {
        "n_cities": int(len(table)),
        "events_total": int(table.n_events.sum()),
        "classified_events": int(table.n_classified.sum()),
        "n_with_states": int(table.k_star.notna().sum()),
        "n_fallback": int(table.k_fallback.eq(True).sum()),
        "k_counts": {
            str(int(k)): int(n)
            for k, n in table.k_star.value_counts().sort_index().items()
        },
        "class_share_pooled": (counts / counts.sum()).round(4).to_dict(),
        "results_text": results_text(table),
    }


def inventory(table, cities):
    """Supplementary Table 6: region, city, provider, events, K (* = fallback), C, G."""
    regions = pd.read_csv(C.REGIONS_CSV).set_index("city_dir").region
    names = cities.set_index("city_dir").city_name
    if set(regions.index) != set(table.city) or not regions.isin(REGION_ORDER).all():
        raise ValueError(f"{C.REGIONS_CSV} must give one listed region for every city")
    k = table.k_star.map(lambda v: "–" if pd.isna(v) else str(int(v)))
    k = k.where(~table.k_fallback.eq(True), k + "*")
    rows = pd.DataFrame(
        {
            "region": table.city.map(regions),
            "city": table.city.map(names),
            "provider": table.provider.map(C.PROVIDER_LABEL),
            "events": table.n_events,
            "K": k,
            "C": table.n_Corridor,
            "G": table.n_Gridded,
        }
    )
    if rows.provider.isna().any():
        raise ValueError(f"Unknown provider label; expected {sorted(C.PROVIDER_LABEL)}")
    rows["region"] = pd.Categorical(rows.region, REGION_ORDER, ordered=True)
    return rows.sort_values(["region", "city"]).reset_index(drop=True)


def main():
    cities = pd.read_csv(C.CITIES_CSV)
    rows = []
    for city in cities.itertuples():
        path = C.OUT / "metrics" / f"{city.city_dir}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing per-city result: {path}")
        rows.append(city_row(city, json.loads(path.read_text())))
    table = pd.DataFrame(rows)[SUMMARY_COLUMNS]
    if len(table) != 100 or table.city.duplicated().any():
        raise ValueError(f"Expected 100 unique cities, found {len(table)}")
    table.to_csv(C.OUT / "cities_summary.csv", index=False)
    summary = summarize(table)
    (C.OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    inventory(table, cities).to_csv(C.OUT / "supplementary_table6.csv", index=False)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
