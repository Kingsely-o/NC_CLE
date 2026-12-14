"""Class comparisons at K = 3..8 (optional diagnostic, outside the current numbered manuscript, and the
supplementary figure): counts per K. Same rows, order and colour rule as
figS_k_sensitivity.py. Output: out/K_SENSITIVITY_FACTS.md,
out/k_sensitivity_facts.json.
Usage: python s6f_k_sensitivity_facts.py
"""
import json
import sys

sys.path.insert(0, '.')
import numpy as np
import pandas as pd

import config as C
import figstyle as F

S = pd.read_csv(C.OUT / "cities_summary.csv")
S = S[(S.status == "ok") & (S.rank_events <= C.NCITY)].reset_index(drop=True)
MET = F.load_metrics()


def cell(v, key, null):
    """'exp' / 'opp' / 'unc' / 'na' exactly as figS_k_sensitivity.cell_colour (expect_gt=True)."""
    if not v.get("ok"):
        return "na", None
    est = v.get("Q") if key == "diversity" else v.get("delta")
    lo, hi = v.get("ci", [None, None])
    if est is None or lo is None or not np.isfinite(est):
        return "na", None
    if lo > null:
        return "exp", est
    if hi < null:
        return "opp", est
    return "unc", est


def main():
    rows = S[S.k_star.notna() & (S.eligible_cg == True)].copy()      # noqa: E712
    rows["k_star"] = rows.k_star.astype(int)
    rows["delta"] = [MET[city].get("phase", {}).get(str(int(k)), {}).get("delta", np.nan)
                     for city, k in zip(rows.city, rows.k_star)]
    rows = rows.sort_values(["k_star", "delta"], ascending=[True, False]).reset_index(drop=True)
    out = {"n_cities": len(rows), "k_star_counts": rows.k_star.value_counts().sort_index().to_dict()}
    names = pd.read_csv(C.CITIES_CSV).set_index("city_dir").city_name
    for key, null in (("diversity", 1.0), ("phase", 0.0)):
        tab, est_side, per_city = {}, {}, {}
        for r in rows.itertuples():
            m = MET[r.city][key]
            per_city[r.city] = {k: cell(m.get(str(k), {}), key, null) for k in C.KRANGE}
        for k in C.KRANGE:
            cs = [per_city[c][k] for c in rows.city]
            tab[k] = {t: sum(x[0] == t for x in cs) for t in ("exp", "opp", "unc", "na")}
            sup = [x[1] for x in cs if x[0] != "na"]
            est_side[k] = {"n_supported": len(sup), "n_expected_side": int(sum((e > null) for e in sup))}
        sel = [per_city[r.city][r.k_star][0] for r in rows.itertuples()]
        allk_exp = [c for c in rows.city if all(per_city[c][k][0] == "exp" for k in C.KRANGE)]
        allk_side = [c for c in rows.city
                     if all(per_city[c][k][0] != "na" and per_city[c][k][1] > null for k in C.KRANGE)]
        any_opp = [c for c in rows.city if any(per_city[c][k][0] == "opp" for k in C.KRANGE)]
        any_exp = [c for c in rows.city if any(per_city[c][k][0] == "exp" for k in C.KRANGE)]
        out[key] = {"cells_by_K": tab, "point_side_by_K": est_side,
                    "selected_K": {t: sel.count(t) for t in ("exp", "opp", "unc", "na")},
                    "cities_exp_all_K": [names.get(c, c) for c in allk_exp],
                    "n_cities_side_all_K": len(allk_side),
                    "n_cities_any_opp": len(any_opp), "n_cities_any_exp": len(any_exp),
                    "cells_total": {t: sum(tab[k][t] for k in C.KRANGE) for t in ("exp", "opp", "unc", "na")}}
    (C.OUT / "k_sensitivity_facts.json").write_text(json.dumps(out, indent=1, default=int))
    L = ["# Class comparisons at K = 3..8", "",
         f"Cities: {out['n_cities']}; selected-K blocks: {out['k_star_counts']}", ""]
    for key in ("diversity", "phase"):
        o = out[key]
        L += [f"## {key}", "", "| K | expected | opposite | uncertain | NA | supported | point on expected side |",
              "|---|---|---|---|---|---|---|"]
        for k in C.KRANGE:
            t, s = o["cells_by_K"][k], o["point_side_by_K"][k]
            L.append(f"| {k} | {t['exp']} | {t['opp']} | {t['unc']} | {t['na']} | {s['n_supported']} | {s['n_expected_side']} |")
        L += ["", f"- all cells: {o['cells_total']}",
              f"- at selected K: {o['selected_K']}",
              f"- cities with expected-direction interval at every K: {len(o['cities_exp_all_K'])} "
              f"({', '.join(o['cities_exp_all_K'])})",
              f"- cities with point estimate on the expected side at every K: {o['n_cities_side_all_K']}",
              f"- cities with >=1 expected-direction cell: {o['n_cities_any_exp']}; with >=1 opposite cell: {o['n_cities_any_opp']}", ""]
    (C.OUT / "K_SENSITIVITY_FACTS.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
