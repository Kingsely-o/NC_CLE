"""S6 - event-level formation-recovery phase dependence I_asym (one row per CLE).

The paper's I_asym is a matrix statistic: the mean total-variation distance
between the formation and recovery next-state distributions over supported
source rows. Here the same quantity is computed inside each event:

  transitions  exactly as the S3 phase contrast: the event's dense active-index range,
               missing indices = S0, birth S0 -> first state in formation,
               dissolution last state -> S0 in recovery, self-transitions kept;
               a source frame is formation when its index <= the first
               maximum-area frame
  I_e          mean over source rows with >= 1 formation and >= 1 recovery
               transition of 0.5 * sum_j |P_form(i,j) - P_rec(i,j)|
               (unweighted over rows, as the paper)
  base_e       mean I_e over N_PERM permutations of the event's own phase
               labels (row set recomputed per permutation; permutations with
               no common row skipped). This is the event-level analogue of
               the paper's permutation baseline: a few transitions per row
               inflate a raw TV distance even with no phase dependence.
  J_e          I_e - base_e (baseline-adjusted; 0 = no more phase dependence
               than a random split of the event's own transitions)
  I_w, J_w     the same with rows weighted by their transition counts
  I_nd, J_nd   the same without the birth (S0 -> first) and dissolution
               (last -> S0) transitions: events have no internal gaps (events
               with gaps fail the event quality control), so dissolution is the only
               transition into S0 and is always labelled recovery; with the
               peak on the last or second-to-last frame the recovery phase is
               that single step and I = 1 by construction
Computed at every K = 3..8; K* is the city's selected resolution.
Output: out/event_iasym/<city>.parquet
Usage:  python s6_event_iasym.py --city Athens
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
import config as C
from s3_metrics import event_transitions, load_city

N_PERM = 200
OUT = C.OUT / "event_iasym"


def event_iasym(src, dst, gro, K, rng):
    """Observed and permutation-baseline I for one event (vectorized over perms)."""
    n, S = len(src), K + 1
    G = np.vstack([gro, rng.permuted(np.tile(gro, (N_PERM, 1)), axis=1)])   # (P+1, n)
    P1 = G.shape[0]
    p = np.repeat(np.arange(P1), n)
    cell = np.tile(src * S + dst, P1)
    g = G.ravel()
    Cg = np.bincount(p[g] * S * S + cell[g], minlength=P1 * S * S).reshape(P1, S, S)
    Cr = np.bincount(p[~g] * S * S + cell[~g], minlength=P1 * S * S).reshape(P1, S, S)
    ng, nr = Cg.sum(2), Cr.sum(2)                                # (P1, S)
    both = (ng >= 1) & (nr >= 1)
    tv = 0.5 * np.abs(Cg / np.maximum(ng, 1)[..., None]
                      - Cr / np.maximum(nr, 1)[..., None]).sum(2)
    nrow = both.sum(1)
    w = (ng + nr) * both
    with np.errstate(invalid="ignore", divide="ignore"):
        I = np.where(nrow > 0, (tv * both).sum(1) / nrow, np.nan)
        Iw = np.where(nrow > 0, (tv * w).sum(1) / w.sum(1), np.nan)
    return (I[0], np.nanmean(I[1:]) if np.isfinite(I[1:]).any() else np.nan,
            Iw[0], np.nanmean(Iw[1:]) if np.isfinite(Iw[1:]).any() else np.nan,
            int(nrow[0]), int(gro.sum()), int((~gro).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)
    ev, fr, ks = load_city(a.city)
    meta = pd.read_csv(C.CITIES_CSV).set_index("city_dir").loc[a.city]
    keep = ["day", "cles_id", "cls", "template", "alpha", "site", "n_active",
            "first_idx", "last_idx", "peak_idx", "peak_km2", "peak_hour", "weekend", "D_e"]
    out = ev[keep].copy()
    out.insert(0, "city", a.city)
    out["provider"], out["res_m"] = meta.provider, float(meta.res_m)
    out["k_star"] = ks.get("k_star")
    out["k_fallback"] = ks.get("fallback")
    out["n_span"] = out.last_idx - out.first_idx + 1
    if ks.get("k_star"):
        key = pd.MultiIndex.from_frame(out[["day", "cles_id"]])
        for k in C.KRANGE:
            tr = event_transitions(fr, ev, k)
            res = {kk: event_iasym(s, d, g, k, rng) for kk, (s, d, g) in tr.items()}
            rnd = {kk: event_iasym(s[1:-1], d[1:-1], g[1:-1], k, rng)
                   for kk, (s, d, g) in tr.items() if len(s) > 2}
            arr = np.array([res.get(kk, (np.nan,) * 4 + (0, 0, 0)) for kk in key], float)
            out[f"I_K{k}"], out[f"base_K{k}"] = arr[:, 0], arr[:, 1]
            out[f"J_K{k}"] = arr[:, 0] - arr[:, 1]
            out[f"Iw_K{k}"], out[f"Jw_K{k}"] = arr[:, 2], arr[:, 2] - arr[:, 3]
            out[f"rows_K{k}"] = arr[:, 4]
            nd = np.array([rnd.get(kk, (np.nan,) * 4 + (0, 0, 0)) for kk in key], float)
            out[f"I_nd_K{k}"], out[f"J_nd_K{k}"] = nd[:, 0], nd[:, 0] - nd[:, 1]
            if k == C.KRANGE[0]:
                out["n_form"], out["n_rec"] = arr[:, 5], arr[:, 6]
        ksel = int(ks["k_star"])
        for c in ("I", "base", "J", "Iw", "Jw", "rows", "I_nd", "J_nd"):
            out[c] = out[f"{c}_K{ksel}"]
    out.to_parquet(OUT / f"{a.city}.parquet", index=False)
    j = out.get("J", pd.Series(dtype=float))
    print(f"DONE S6 {a.city}: n={len(out)} K*={ks.get('k_star')} "
          f"I defined={int(out.get('I', pd.Series(dtype=float)).notna().sum())} "
          f"J mean={j.mean():.4f} median={j.median():.4f}", flush=True)


if __name__ == "__main__":
    main()
