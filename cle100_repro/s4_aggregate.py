"""S4 - pool the per-city JSONs (out/metrics/<city>.json) into figure tables.

Outputs
  out/cities_summary.csv   one row per city: coordinates, n, class counts,
                           alpha summary, K*, eligibility, 8a/8b/8c at K*
  out/summary.json         denominators, counts of directions, pooled 8a
                           (DerSimonian-Laird random effects over city AMEs)
Usage: python s4_aggregate.py
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
import config as C

MET = C.OUT / "metrics"


def dl_pool(est, se):
    """DerSimonian-Laird random-effects pooled mean, 95% CI, tau2, I2."""
    est, se = np.asarray(est, float), np.asarray(se, float)
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    est, se = est[ok], se[ok]
    w = 1 / se ** 2
    mu_fe = (w * est).sum() / w.sum()
    Q = (w * (est - mu_fe) ** 2).sum()
    df = len(est) - 1
    Cc = w.sum() - (w ** 2).sum() / w.sum()
    tau2 = max((Q - df) / Cc, 0.0)
    wr = 1 / (se ** 2 + tau2)
    mu = (wr * est).sum() / wr.sum()
    semu = np.sqrt(1 / wr.sum())
    I2 = max((Q - df) / Q, 0.0) if Q > 0 else 0.0
    return {"mean": float(mu), "ci": [float(mu - 1.96 * semu), float(mu + 1.96 * semu)],
            "tau2": float(tau2), "I2": float(I2), "k": int(len(est)),
            "sd_between": float(np.sqrt(tau2))}


def _zero_share(j):
    a = j["alpha"]
    fz = a.get("frac_zero")
    if fz is None or not np.isfinite(fz) or a["n"] == 0:
        return 1.0
    if a["n"] < j["n_events"] and j.get("frac_zero_basis") != "alpha":
        fz = fz * j["n_events"] / a["n"]          # legacy all-events basis
    return float(min(fz, 1.0))


def main():
    cities = pd.read_csv(C.CITIES_CSV)
    rows = []
    for c in cities.itertuples():
        p = MET / f"{c.city_dir}.json"
        if not p.exists():
            rows.append({"city": c.city_dir, "status": "missing"})
            continue
        j = json.loads(p.read_text())
        ks = j.get("k_star")
        am = j.get("ame", {})
        dv = j["diversity"].get(str(ks), {}) if ks else {}
        ph = j["phase"].get(str(ks), {}) if ks else {}
        r = {"city": c.city_dir, "status": "ok", "lat": c.lat, "lng": c.lng,
             "provider": c.provider, "res_m": c.res_m,
             "n_events": j["n_events"], "n_classified": j["n_classified"],
             "n_tributary": j["n_tributary"],
             **{f"n_{c}": int(j["class_counts"].get(c, 0)) for c in C.CLASS_ORDER},
             "alpha_n": j["alpha"]["n"], "alpha_med": j["alpha"]["median"],
             "alpha_q25": j["alpha"]["q25"], "alpha_q75": j["alpha"]["q75"],
             # zero share among alpha-CARRYING events (metrics written before
             # 2026-10-27 stored the all-events fraction; rescale by n/alpha_n)
             "alpha_zero": _zero_share(j),
             "alpha_elig": bool(j["alpha"]["n"] >= C.ALPHA_MIN_EVENTS
                                and _zero_share(j) <= C.ALPHA_MAX_ZERO
                                and j["alpha"]["q75"] > j["alpha"]["q25"]
                                and j["alpha"].get("n_distinct", 0) >= C.N_DECILES),
             "k_star": ks, "k_fallback": j.get("k_fallback"),
             "eligible_cg": j["eligible_cg"], "dominance_mean": j["dominance_mean"],
             "ame_ok": am.get("ok", False), "ame_sd": am.get("ame_sd"),
             "ame_sd_lo": (am.get("ci_sd") or [None, None])[0],
             "ame_sd_hi": (am.get("ci_sd") or [None, None])[1],
             "ame_005": am.get("ame_005"),
             "ame_005_lo": (am.get("ci_005") or [None, None])[0],
             "ame_005_hi": (am.get("ci_005") or [None, None])[1],
             "sd_alpha": am.get("sd_alpha"), "ame_n": am.get("n"),
             "Q": dv.get("Q"), "Q_lo": (dv.get("ci") or [None, None])[0],
             "Q_hi": (dv.get("ci") or [None, None])[1], "Q_ok": dv.get("ok", False),
             "Q_model": dv.get("model"),
             "delta": ph.get("delta"), "delta_lo": (ph.get("ci") or [None, None])[0],
             "delta_hi": (ph.get("ci") or [None, None])[1], "delta_ok": ph.get("ok", False),
             "I_C": ph.get("I_Corridor"), "I_G": ph.get("I_Gridded"),
             "n_rows": len(ph.get("rows", []))}
        rows.append(r)
    t = pd.DataFrame(rows)
    # city sets: rank by retained events (1 = most); figures keep rank <= NCITY
    t["rank_events"] = t.n_events.fillna(0).rank(ascending=False, method="first").astype(int)
    t.to_csv(C.OUT / "cities_summary.csv", index=False)
    s = summarize(t, C.NCITY)
    (C.OUT / "summary.json").write_text(json.dumps(s, indent=1, default=float))
    print(json.dumps(s, indent=1, default=float))
    sets = {str(n): summarize(t, n) for n in (100, 90, 80)}
    (C.OUT / "summary_sets.json").write_text(json.dumps(sets, indent=1, default=float))


def summarize(t, ncity):
    ok = t[(t.status == "ok") & (t.rank_events <= ncity)]
    a = ok[(ok.ame_ok == True) & (ok.alpha_elig == True)].copy()
    a["se"] = (a.ame_sd_hi - a.ame_sd_lo) / 3.92
    pooled = dl_pool(a.ame_sd, a.se) if len(a) >= 3 else {}
    q = ok[ok.Q_ok == True]
    d = ok[ok.delta_ok == True]
    cls_tot = ok[[f"n_{c}" for c in C.CLASS_ORDER]].sum()
    s = {"n_cities": int(len(ok)), "n_missing": int((t.status != "ok").sum()),
         "min_events_in_set": int(ok.n_events.min()) if len(ok) else None,
         "n_with_states": int(ok.k_star.notna().sum()),
         "class_share_pooled": (cls_tot / cls_tot.sum()).round(4).to_dict(),
         "k_counts": ok.k_star.value_counts().sort_index().to_dict(),
         "n_eligible_cg": int(ok.eligible_cg.sum()),
         "n_alpha_elig": int(ok.alpha_elig.sum()),
         "ame": {"n": int(len(a)), "n_negative": int((a.ame_sd < 0).sum()),
                 "n_ci_excl0_neg": int((a.ame_sd_hi < 0).sum()),
                 "n_ci_excl0_pos": int((a.ame_sd_lo > 0).sum()),
                 "pooled_per_sd": pooled},
         "diversity": {"n": int(len(q)), "n_gt1": int((q.Q > 1).sum()),
                       "n_ci_excl1_gt": int((q.Q_lo > 1).sum()),
                       "n_ci_excl1_lt": int((q.Q_hi < 1).sum()),
                       "median_Q": float(q.Q.median()) if len(q) else None},
         "phase": {"n": int(len(d)), "n_positive": int((d.delta > 0).sum()),
                   "n_ci_excl0_pos": int((d.delta_lo > 0).sum()),
                   "n_ci_excl0_neg": int((d.delta_hi < 0).sum()),
                   "median_delta": float(d.delta.median()) if len(d) else None},
         "events_total": int(ok.n_events.sum())}
    return s


if __name__ == "__main__":
    main()
