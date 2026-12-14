"""Optional historical diagnostic; not a current-manuscript result.

S6b - matrix-level I_asym by within-city alpha tercile (paper definition).

Per-event I_asym rests on ~1-2 source rows per event, so its noise could hide
an alpha effect. This check keeps the paper's matrix statistic: within each
alpha-eligible city with a state model, events are split into within-city
alpha terciles; each tercile's formation and recovery transitions (S3 rules)
are pooled into two matrices; I_asym is the mean TV distance over the source
rows with >= 50 transitions in each phase in all three terciles (identical
rows across terciles); each tercile is corrected by its own 200-draw
phase-label permutation baseline (J_t = I_t - base_t). The contrast
D = J_T3 - J_T1 (most meshed minus most open) gets a 500-draw event bootstrap
within terciles, rows and baselines fixed (as the S3 phase contrast).
Output: out/tercile_matrix/<city>.json
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
import config as C
from s3_metrics import event_transitions, load_city

OUT = C.OUT / "tercile_matrix"


def rank_rt(x, seed=C.SEED):
    """Within-city rank with ties broken at random (seeded). Event tables are
    sorted by (day, cles_id), so rank(method="first") alone would split tied
    alpha values (mostly zeros) by date."""
    return x.sample(frac=1.0, random_state=seed).rank(method="first").reindex(x.index)


def counts(src, dst, gro, S):
    Cg = np.bincount(src[gro] * S + dst[gro], minlength=S * S).reshape(S, S)
    Cr = np.bincount(src[~gro] * S + dst[~gro], minlength=S * S).reshape(S, S)
    return Cg, Cr


def tv_I(Cg, Cr, rows):
    Pg = Cg[rows] / np.maximum(Cg[rows].sum(1, keepdims=True), 1)
    Pr = Cr[rows] / np.maximum(Cr[rows].sum(1, keepdims=True), 1)
    return float((0.5 * np.abs(Pg - Pr).sum(1)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    S_ = pd.read_csv(C.OUT / "cities_summary.csv").set_index("city")
    if not (S_.loc[a.city, "alpha_elig"] == True and pd.notna(S_.loc[a.city, "k_star"])):  # noqa: E712
        print(f"SKIP S6b {a.city}: not alpha-eligible or no state model"); return
    rng = np.random.default_rng(C.SEED)
    ev, fr, ks = load_city(a.city)
    K = int(ks["k_star"]); S = K + 1
    tr = event_transitions(fr, ev, K)
    e = ev.dropna(subset=["alpha"]).copy()
    e = e[[(d, c) in tr for d, c in zip(e.day, e.cles_id)]]
    e["t"] = pd.qcut(rank_rt(e.alpha), 3, labels=False)
    lists = {t: [tr[(d, c)] for d, c in zip(g.day, g.cles_id)] for t, g in e.groupby("t")}
    cat = {t: tuple(np.concatenate([x[i] for x in L]) for i in range(3)) for t, L in lists.items()}
    Cs = {t: counts(*cat[t], S) for t in cat}
    sup = np.ones(S, bool)
    for t, (Cg, Cr) in Cs.items():
        sup &= (Cg.sum(1) >= C.MIN_ROW_TRANSITIONS) & (Cr.sum(1) >= C.MIN_ROW_TRANSITIONS)
    rows = np.flatnonzero(sup)
    res = {"city": a.city, "K": K, "n_by_tercile": {str(t): len(L) for t, L in lists.items()},
           "alpha_cut": [float(e.loc[e.t == t, "alpha"].max()) for t in (0, 1)],
           "rows": rows.tolist()}
    if len(rows) == 0:
        res["ok"] = False
    else:
        res["ok"] = True
        base = {}
        for t in cat:
            src, dst, gro = cat[t]
            I = tv_I(*Cs[t], rows)
            perms = [tv_I(*counts(src, dst, rng.permutation(gro), S), rows)
                     for _ in range(C.N_PERM_PHASE)]
            base[t] = float(np.mean(perms))
            res[f"I_T{t+1}"], res[f"base_T{t+1}"], res[f"J_T{t+1}"] = I, base[t], I - base[t]
        res["D"] = res["J_T3"] - res["J_T1"]
        boots = []
        for _ in range(C.N_BOOT):
            J = {}
            for t in (0, 2):
                L = lists[t]
                take = rng.integers(0, len(L), len(L))
                s_ = tuple(np.concatenate([L[i][j] for i in take]) for j in range(3))
                J[t] = tv_I(*counts(*s_, S), rows) - base[t]
            boots.append(J[2] - J[0])
        res["ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    (OUT / f"{a.city}.json").write_text(json.dumps(res, indent=1))
    print(f"DONE S6b {a.city}: K={K} rows={rows.tolist()} D={res.get('D')} ci={res.get('ci')}", flush=True)


if __name__ == "__main__":
    main()
