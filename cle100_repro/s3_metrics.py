"""S3 - per-city coverage, network classes, local meshedness and state metadata.

These are the per-city quantities of Fig. 6a-c and Supplementary Table 6.
event_transitions() is the transition accounting of the event-level index
(Supplementary Note 8), used by s6_event_iasym.py: within an event's active-index
range, indices without a retained active state are S0; boundary S0 observations
supply birth (formation) and dissolution (recovery); self-transitions are kept;
source frames up to the first maximum-extent frame belong to formation.
Output: out/metrics/<city>.json
Usage:  python s3_metrics.py --city Athens
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import config as C
from s2_states import retained_frames

OUT = C.OUT / "metrics"


def load_city(city):
    """Events with class, meshedness and peak frame; frames with state labels."""
    fr = retained_frames(city)
    sub = pd.read_parquet(C.SUB_DIR / f"{city}.parquet")
    sub["cls"] = sub.template.map(C.CLASS_FROM_TEMPLATE)
    ev = (
        fr.groupby(["day", "cles_id"]).agg(n_active=("frame_idx", "size")).reset_index()
    )
    peak = fr.loc[
        fr.groupby(["day", "cles_id"]).area_km2.idxmax(),
        ["day", "cles_id", "frame_idx"],
    ].rename(columns={"frame_idx": "peak_idx"})
    ev = ev.merge(peak, on=["day", "cles_id"]).merge(
        sub[["day", "cles_id", "cls", "template", "alpha"]],
        on=["day", "cles_id"],
        how="left",
    )
    ks_path = C.ROOT / "work" / "states" / f"{city}_kselect.json"
    ks = json.loads(ks_path.read_text()) if ks_path.exists() else {"k_star": None}
    st_path = C.ROOT / "work" / "states" / f"{city}.parquet"
    if ks.get("k_star") and st_path.exists():
        fr = fr.merge(
            pd.read_parquet(st_path), on=["day", "cles_id", "frame_idx"], how="left"
        )
    return ev, fr, ks


def event_transitions(fr, ev, k):
    """Per event: arrays (src, dst, formation_flag) incl. S0 gaps and endpoints."""
    col = f"state_K{k}"
    out = {}
    peak = ev.set_index(["day", "cles_id"]).peak_idx
    for key, g in fr.groupby(["day", "cles_id"], sort=False):
        fi = g.frame_idx.to_numpy()
        st = g[col].to_numpy()
        if np.isnan(st.astype(float)).any():
            continue
        lo, hi = int(fi.min()), int(fi.max())
        full = np.zeros(hi - lo + 1, int)
        full[fi - lo] = st.astype(int) + 1  # S0 = 0, states 1..K
        pk = int(peak.loc[key])
        seq = np.r_[0, full, 0]
        src, dst = seq[:-1], seq[1:]
        # phase of the source frame (frame idx lo-1 .. hi): formation if <= peak
        src_idx = np.arange(lo - 1, hi + 1)
        formation = src_idx <= pk
        formation[0] = True  # birth
        formation[-1] = False  # dissolution
        out[key] = (src, dst, formation)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ev, _, ks = load_city(a.city)
    cc = ev.cls.value_counts()
    alpha = ev.alpha.dropna()
    out = {
        "city": a.city,
        "n_events": int(len(ev)),
        "n_classified": int(ev.cls.notna().sum()),
        "n_tributary": int((ev.template == "tributary").sum()),
        "class_counts": {c: int(cc.get(c, 0)) for c in C.CLASS_ORDER},
        "alpha": {
            "n": int(len(alpha)),
            "median": float(alpha.median()),
            "q25": float(alpha.quantile(0.25)),
            "q75": float(alpha.quantile(0.75)),
            "frac_zero": float(alpha.eq(0).mean()) if len(alpha) else np.nan,
        },
        "k_star": ks.get("k_star"),
        "k_fallback": ks.get("fallback"),
        "k_table": {
            kk: {"ari": v["ari"], "min_share": v["min_share"]}
            for kk, v in ks.get("table", {}).items()
        },
    }
    (OUT / f"{a.city}.json").write_text(json.dumps(out, indent=1, default=float))
    print(
        f"DONE S3 {a.city}: n={out['n_events']} classes={out['class_counts']} "
        f"alpha med={out['alpha']['median']:.3f} K*={out['k_star']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
