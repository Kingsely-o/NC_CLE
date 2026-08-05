"""The same descriptor space at several resolutions, side by side.

Refits the same normalised descriptor matrix at each candidate K and
writes per-K labels, catalogues and centroids, so that resolutions can be
compared on identical inputs. The state layer is not touched; this is a
diagnostic, and figures/fig_state_separation.py draws it.

Output per K under <CLE_OUT>/k_sweep:
  frame_states_K{k}.csv.gz  event_id, day, frame_index, state
  catalog_K{k}.csv          per-state descriptor medians, support, tag
  centroids_K{k}.csv        cluster centres in normalised space
  summary.json              bounds, supports, tags, seeds
"""
from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from cle import paths
from cle.descriptors import AUXILIARY, DESCRIPTORS
from cle.states import (BATCH_SIZE, PRODUCTION_INITS, SEED, active_mask,
                        normalise, robust_bounds, tag_states)

OUT = paths.OUT_DIR / "k_sweep"
KS = [3, 4, 5]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(paths.require(paths.INPUT_DIR / paths.FRAME_FEATURES))
    mask = active_mask(df)
    active = df[mask].reset_index(drop=True)
    bounds = robust_bounds(active)
    Xn = normalise(df, bounds)

    summary = {"bounds": bounds,
               "seeds": {"kmeans": SEED, "n_init": PRODUCTION_INITS},
               "per_k": {}}
    for k in KS:
        km = MiniBatchKMeans(k, random_state=SEED, n_init=PRODUCTION_INITS,
                             batch_size=BATCH_SIZE, max_iter=240)
        km.fit(Xn[mask])
        lab = km.predict(Xn[mask])

        tmp = active.assign(cluster=lab)
        med = tmp.groupby("cluster")[DESCRIPTORS + AUXILIARY].median()
        order = med.sort_values("size").index.tolist()
        mapping = {int(c): f"S{i + 1}" for i, c in enumerate(order)}

        state = np.array(["S0"] * len(df), dtype=object)
        state[mask] = pd.Series(lab).map(mapping).to_numpy()
        out = df[["event_id", "day", "frame_index"]].copy()
        out["state"] = state
        with gzip.open(OUT / f"frame_states_K{k}.csv.gz", "wt", newline="") as f:
            out.to_csv(f, index=False)

        cat = med.rename(index=mapping).loc[[f"S{i + 1}" for i in range(k)]]
        cat = (cat.rename_axis("state").reset_index())
        supp = pd.Series(state).value_counts()
        cat["support_n"] = cat["state"].map(supp)
        cat["support_fraction"] = cat["support_n"] / len(df)
        anchor = pd.DataFrame([{"state": "S0",
                                **{c: 0.0 for c in DESCRIPTORS + AUXILIARY},
                                "support_n": int(supp.get("S0", 0)),
                                "support_fraction": float(supp.get("S0", 0)) / len(df)}])
        cat = pd.concat([anchor, cat], ignore_index=True)
        cat["state_tag"] = cat["state"].map(tag_states(cat))
        cat.to_csv(OUT / f"catalog_K{k}.csv", index=False)

        # cluster centres in normalised space
        cent = pd.DataFrame(km.cluster_centers_, columns=DESCRIPTORS)
        cent["state"] = [mapping[i] for i in range(k)]
        cent.to_csv(OUT / f"centroids_K{k}.csv", index=False)

        summary["per_k"][k] = {
            "support_fraction": {s: round(float(supp.get(s, 0)) / len(df), 4)
                                 for s in ["S0"] + [f"S{i+1}" for i in range(k)]},
            "tags": dict(zip(cat["state"], cat["state_tag"])),
        }
        print(f"K={k}: " + "  ".join(
            f"{r.state}={r.state_tag}({r.support_fraction:.0%})"
            for r in cat.itertuples() if r.state != "S0"), flush=True)

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
