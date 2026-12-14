"""S6 - event-level formation-recovery phase index I_asym (one row per CLE; Fig. 6d).

The class-level I_asym is the mean total-variation distance between the
formation and recovery next-state distributions over supported source rows.
Here the same quantity is computed inside each event at the city's selected K
(Supplementary Note 8):

  transitions  s3_metrics.event_transitions: the event's dense active-index
               range, indices without a retained active state = S0, birth
               S0 -> first state in formation, dissolution last state -> S0 in
               recovery, self-transitions kept; a source frame is formation when
               its index <= the first maximum-extent frame
  I            mean over source rows with >= 1 formation and >= 1 recovery
               transition of 0.5 * sum_j |P_form(i,j) - P_rec(i,j)|, unweighted
               over rows and without a 50-transition floor; undefined when no
               source state occurs in both phases
Output: out/event_iasym/<city>.parquet
Usage:  python s6_event_iasym.py --city Athens
"""

import argparse
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import config as C
from s3_metrics import event_transitions, load_city

OUT = C.OUT / "event_iasym"


def event_iasym(src, dst, formation, K):
    """Index I, number of shared source rows, formation and recovery counts."""
    S = K + 1
    Cf = np.bincount(src[formation] * S + dst[formation], minlength=S * S).reshape(S, S)
    Cr = np.bincount(src[~formation] * S + dst[~formation], minlength=S * S).reshape(
        S, S
    )
    nf, nr = Cf.sum(1), Cr.sum(1)
    both = (nf >= 1) & (nr >= 1)
    if not both.any():
        return np.nan, 0, int(formation.sum()), int((~formation).sum())
    tv = 0.5 * np.abs(Cf[both] / nf[both, None] - Cr[both] / nr[both, None]).sum(1)
    return (
        float(tv.mean()),
        int(both.sum()),
        int(formation.sum()),
        int((~formation).sum()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ev, fr, ks = load_city(a.city)
    out = ev[
        ["day", "cles_id", "cls", "template", "alpha", "n_active", "peak_idx"]
    ].copy()
    out.insert(0, "city", a.city)
    out["k_star"] = ks.get("k_star")
    out["k_fallback"] = ks.get("fallback")
    if ks.get("k_star"):
        k = int(ks["k_star"])
        transitions = event_transitions(fr, ev, k)
        values = {
            key: event_iasym(s, d, f, k) for key, (s, d, f) in transitions.items()
        }
        keys = zip(out.day, out.cles_id)
        rows = np.array([values.get(key, (np.nan, 0, 0, 0)) for key in keys], float)
        out["I"], out["rows"] = rows[:, 0], rows[:, 1].astype(int)
        out["n_form"], out["n_rec"] = rows[:, 2].astype(int), rows[:, 3].astype(int)
    out.to_parquet(OUT / f"{a.city}.parquet", index=False)
    index = out.get("I", pd.Series(dtype=float))
    print(
        f"DONE S6 {a.city}: n={len(out)} K*={ks.get('k_star')} "
        f"I defined={int(index.notna().sum())} mean={index.mean():.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
