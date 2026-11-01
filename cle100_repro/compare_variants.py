"""Compare the base and skel (alternative graph representation of the road network) variants
and the 100/90/80 city sets. Reads out*/cities_summary.csv, out*/summary_sets.json
and the substrate parquets; prints the table and writes out/COMPARISON.md.
Usage: python compare_variants.py
"""
import json
import sys

sys.path.insert(0, '.')
import numpy as np
import pandas as pd

import config as C

VARS = {"base": C.ROOT / "out", "skel": C.ROOT / "out_skel"}
SUBS = {"base": C.DATA / "substrate", "skel": C.DATA / "substrate_skel"}
L = []


def say(s=""):
    print(s); L.append(s)


def main():
    S = {v: pd.read_csv(p / "cities_summary.csv") for v, p in VARS.items() if (p / "cities_summary.csv").exists()}
    J = {v: json.loads((p / "summary_sets.json").read_text()) for v, p in VARS.items() if (p / "summary_sets.json").exists()}
    say("# Variant comparison (2026-10-27)\n")
    say("## City-level denominators and headline results\n")
    say("| variant | set | cities | min events | states | C–G elig | α elig | 8a neg / CI<0 / pooled | 8b >1 / CI>1 / median | 8c >0 / CI>0 |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for v, j in J.items():
        for n, s in j.items():
            p = s["ame"]["pooled_per_sd"] or {}
            say(f"| {v} | {n} | {s['n_cities']} | {s['min_events_in_set']} | {s['n_with_states']} | "
                f"{s['n_eligible_cg']} | {s['n_alpha_elig']} | "
                f"{s['ame']['n_negative']}/{s['ame']['n']} / {s['ame']['n_ci_excl0_neg']} / "
                f"{p.get('mean', float('nan')):.2f} [{p.get('ci', [np.nan, np.nan])[0]:.2f}, {p.get('ci', [np.nan, np.nan])[1]:.2f}] | "
                f"{s['diversity']['n_gt1']}/{s['diversity']['n']} / {s['diversity']['n_ci_excl1_gt']} / "
                f"{(s['diversity']['median_Q'] or float('nan')):.2f} | "
                f"{s['phase']['n_positive']}/{s['phase']['n']} / {s['phase']['n_ci_excl0_pos']} |")
    say("\n## Pooled class shares (all classified events in the set)\n")
    say("| variant | set | " + " | ".join(C.CLASS_ORDER) + " |")
    say("|---|---|" + "---|" * len(C.CLASS_ORDER))
    for v, j in J.items():
        for n, s in j.items():
            cs = s["class_share_pooled"]
            say(f"| {v} | {n} | " + " | ".join(f"{100 * cs.get(f'n_{c}', 0):.1f}" for c in C.CLASS_ORDER) + " |")
    if len(S) == 2:
        a, b = S["base"].set_index("city"), S["skel"].set_index("city")
        say("\n## Per-city α and class agreement, base vs skel (100 cities)\n")
        fine = a.res_m <= 4
        for lab, m in (("fine (≤4 m)", fine), ("coarse (>4 m)", ~fine), ("all", a.res_m > 0)):
            ia, ib = a[m], b.loc[a[m].index]
            say(f"- {lab}: n={m.sum()}; α-eligible {int(ia.alpha_elig.sum())} → {int(ib.alpha_elig.sum())}; "
                f"median-zero cities {int((ia.alpha_med == 0).sum())} → {int((ib.alpha_med == 0).sum())}; "
                f"mean α-defined share {(ia.alpha_n / ia.n_events).mean():.2f} → {(ib.alpha_n / ib.n_events).mean():.2f}; "
                f"mean zero share {ia.alpha_zero.mean():.2f} → {ib.alpha_zero.mean():.2f}; "
                f"C–G eligible {int(ia.eligible_cg.sum())} → {int(ib.eligible_cg.sum())}; "
                f"cities with Corridor = 0: {int((ia.n_Corridor == 0).sum())} → {int((ib.n_Corridor == 0).sum())}")
        rows = []
        for city in a.index:
            pa, pb = SUBS["base"] / f"{city}.parquet", SUBS["skel"] / f"{city}.parquet"
            if not (pa.exists() and pb.exists()):
                continue
            x = pd.read_parquet(pa, columns=["day", "cles_id", "template", "alpha"])
            y = pd.read_parquet(pb, columns=["day", "cles_id", "template", "alpha"])
            if not len(x) or not len(y):
                continue
            m = x.merge(y, on=["day", "cles_id"], suffixes=("_r", "_s"))
            both = m.dropna(subset=["alpha_r", "alpha_s"])
            rows.append({"city": city, "n": len(m),
                         "class_agree": float((m.template_r == m.template_s).mean()),
                         "alpha_both": float(len(both) / len(m)),
                         "alpha_corr": float(both.alpha_r.corr(both.alpha_s)) if len(both) > 10 else np.nan})
        r = pd.DataFrame(rows).set_index("city")
        r["fine"] = a.loc[r.index, "res_m"] <= 4
        say(f"\n- event-level class agreement (same template): median {r.class_agree.median():.2f} "
            f"(fine {r[r.fine].class_agree.median():.2f}, coarse {r[~r.fine].class_agree.median():.2f})")
        say(f"- event-level α Spearman-like Pearson corr where both defined: median {r.alpha_corr.median():.2f} "
            f"(fine {r[r.fine].alpha_corr.median():.2f}, coarse {r[~r.fine].alpha_corr.median():.2f})")
        r.to_csv(C.ROOT / "out" / "variant_event_agreement.csv")
    (C.ROOT / "out" / "COMPARISON.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
