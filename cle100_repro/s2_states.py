"""S2 - city-specific morphological states (paper selection rule, K = 3..8).

Active frames of retained events (>= 6 active frames, quality screened) with
positive congested extent and complete descriptors are described by the six
shape descriptors, placed on the city's own 5th-95th percentile scale, and
clustered with mini-batch K-means (Supplementary Note 8). Rule: the largest K
with split-half adjusted Rand index >= 0.75 (median of N_SPLITS random frame
halves) and minimum cluster share >= 0.5% is selected; if none qualifies, the
K with the highest split-half agreement is used (fallback flagged). Labels are
written for every candidate K because the selected K is known only after the
sweep; downstream steps use the selected K. States are numbered by increasing
centroid extent.
Output: work/states/<city>.parquet, work/states/<city>_kselect.json
Usage:  python s2_states.py --city Chicago
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, '.')
import config as C

OUTDIR = C.ROOT / "work" / "states"


def retained_frames(city):
    """Active frames used for states and phases, ordered within events."""
    fr = pd.read_parquet(C.DATA / "frames" / f"{city}.parquet")
    days = set(fr.day.astype(str))
    if not days <= set(C.DAYS):
        raise ValueError(f"{city}: frames outside 2-8 February 2026: {sorted(days - set(C.DAYS))}")
    fr = fr[(fr.n_active >= C.MIN_ACTIVE_FRAMES) & (fr.area_km2 > 0)]
    fr = fr.dropna(subset=["solidity", "elong", "branchy", "n_holes"])
    return fr.sort_values(["day", "cles_id", "frame_idx"]).reset_index(drop=True)


def descriptors(fr, res_m):
    """res_m: spatial resolution (m) of the city's congestion data. Size is
    the log of the congested extent in units of res_m squared, the unit in
    which the states of the paper were fitted."""
    d = fr.copy()
    units = np.rint(d.area_km2 * 1e6 / res_m ** 2)
    d["size"] = np.log1p(units)
    d["frag"] = np.log1p(np.maximum(d.n_components, 1) - 1)
    d["elong"] = np.log(np.maximum(d.elong, 1.0))
    d["loops"] = np.log1p(d.n_holes)
    return d


def normalize(d):
    X = d[C.FEATS].to_numpy(float)
    out = np.empty_like(X)
    prm = {}
    for i, f in enumerate(C.FEATS):
        lo, hi = np.nanpercentile(X[:, i], 5), np.nanpercentile(X[:, i], 95)
        rng = hi - lo if hi > lo else 1.0
        out[:, i] = np.clip((X[:, i] - lo) / rng, 0, 1)
        prm[f] = (float(lo), float(hi))
    return out, prm


def km(X, k, seed):
    return MiniBatchKMeans(k, n_init=5, random_state=seed, batch_size=2048).fit(X)


def split_half_ari(X, k, rng, seed):
    n = len(X)
    aris = []
    for s in range(C.N_SPLITS):
        perm = rng.permutation(n)
        A, B = perm[: n // 2], perm[n // 2:]
        ma, mb = km(X[A], k, seed + s), km(X[B], k, seed + 100 + s)
        aris.append(adjusted_rand_score(ma.predict(X), mb.predict(X)))
    return float(np.median(aris))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    a = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    fr = retained_frames(a.city)
    rep = {"city": a.city, "n_frames": int(len(fr)),
           "n_events": int(fr.groupby(["day", "cles_id"]).ngroups)}
    if len(fr) < C.MIN_FRAMES_FOR_STATES:
        rep.update({"k_star": None, "reason": "too few active frames"})
        (OUTDIR / f"{a.city}_kselect.json").write_text(json.dumps(rep, indent=1))
        print(f"DONE S2 {a.city}: NO state model ({len(fr)} frames)", flush=True)
        return
    d = descriptors(fr, float(pd.read_csv(C.CITIES_CSV).set_index("city_dir").res_m[a.city]))
    X, prm = normalize(d)
    rng = np.random.default_rng(C.SEED)
    lab = fr[["day", "cles_id", "frame_idx"]].copy()
    table = {}
    for k in C.KRANGE:
        full = km(X, k, C.SEED)
        order = np.argsort(full.cluster_centers_[:, 0])      # by extent
        remap = np.empty(k, int); remap[order] = np.arange(k)
        labels = remap[full.labels_]
        share = np.bincount(labels, minlength=k) / len(labels)
        ari = split_half_ari(X, k, rng, C.SEED + 10 * k)
        lab[f"state_K{k}"] = labels.astype(np.int8)
        table[k] = {"ari": ari, "min_share": float(share.min()),
                    "shares": [round(float(s), 4) for s in share],
                    "centers": full.cluster_centers_[order].round(4).tolist()}
        print(f"K={k}: ARI={ari:.3f} min_share={share.min():.4f}", flush=True)
    cand = [k for k in C.KRANGE
            if table[k]["ari"] >= C.ARI_THRESH and table[k]["min_share"] >= C.MIN_SHARE]
    if cand:
        k_star, fallback = max(cand), False
    else:
        k_star, fallback = max(C.KRANGE, key=lambda k: table[k]["ari"]), True
    rep.update({"k_star": int(k_star), "fallback": fallback,
                "table": {str(k): v for k, v in table.items()}, "norm": prm})
    lab.to_parquet(OUTDIR / f"{a.city}.parquet", index=False)
    (OUTDIR / f"{a.city}_kselect.json").write_text(json.dumps(rep, indent=1))
    print(f"DONE S2 {a.city}: K*={k_star} (fallback={fallback}), "
          f"{len(fr):,} frames", flush=True)


if __name__ == "__main__":
    main()
