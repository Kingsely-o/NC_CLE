"""Probe for the optional Results S6 application subsection.

Question: does the substrate class, known from the road graph before any
congestion appears, add predictive power for whether an event will spend
most of its REMAINING active life as one dominant cluster, beyond what the
event's own first few active frames already reveal?

Design, fixed before running:
  outcome  D = 1 if the post-window dominance share, the fraction of active
           frames AFTER the observation window with Rmax >= 0.80, is >= 0.5;
           events with fewer than 5 post-window active frames are dropped.
  window   first W active frames (A > 0), W in {3, 6}.
  models   A: substrate class one-hots only
           B: class + early-window summaries + onset covariates
           C: early-window summaries + onset covariates (ablation)
  fit      logistic regression, day-grouped CV (GroupKFold over the corpus days),
           pooled out-of-fold AUC; day-bootstrap CI for AUC(B) - AUC(C).
  banned   peak_cov_km / log_extent (future information), continuous alpha
           as the structural predictor (its coefficient fails the occupancy
           control; the class label is the registered predictor).

Verdict rule, fixed in advance: S6 exists only if the class increment
Delta-AUC(B - C) is positive with a 95% day-bootstrap CI excluding zero at
BOTH window lengths.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from cle import paths

FRAMES = paths.STATE_DIR / "frame_state_table.csv.gz"
EVENTS = paths.DYNAMICS_DIR / "event_dynamics_table.csv"
OUT = paths.DYNAMICS_DIR / "structural_diagnostic_probe.json"

RMAX_DOM = 0.80
POST_MIN = 5
WINDOWS = (3, 6)
N_BOOT = 2000
SEED = 20260801


def build_event_rows(frames: pd.DataFrame, events: pd.DataFrame, window: int) -> pd.DataFrame:
    """One row per usable event: early-window features and post-window outcome."""
    active = frames[frames["A"] > 0].sort_values(["event_id", "frame_index"])
    rows = []
    for event_id, g in active.groupby("event_id", sort=False):
        if len(g) < window + POST_MIN:
            continue
        win = g.iloc[:window]
        post = g.iloc[window:]
        post_dom = float((post["Rmax"] >= RMAX_DOM).mean())
        rows.append(
            {
                "event_id": event_id,
                "day": g["day"].iat[0],
                "outcome": int(post_dom >= 0.5),
                "post_dom_share": post_dom,
                "n_post": len(post),
                "early_rmax_mean": float(win["Rmax"].mean()),
                "early_rmax_max": float(win["Rmax"].max()),
                "early_A_mean": float(win["A"].mean()),
                "early_share_S2": float((win["state"] == "S2").mean()),
                "early_n_states": int(win["state"].nunique()),
            }
        )
    built = pd.DataFrame(rows)
    keep = events[
        ["event_id", "dominant_substrate_type", "sin_h", "cos_h", "weekend"]
    ]
    merged = built.merge(keep, on="event_id", how="inner")
    return merged[merged["dominant_substrate_type"] != "tributary"]


def design_matrices(d: pd.DataFrame) -> dict[str, np.ndarray]:
    classes = pd.get_dummies(d["dominant_substrate_type"], prefix="cls", drop_first=True)
    early = d[
        [
            "early_rmax_mean",
            "early_rmax_max",
            "early_A_mean",
            "early_share_S2",
            "early_n_states",
        ]
    ]
    onset = d[["sin_h", "cos_h", "weekend"]].astype(float)
    return {
        "A": classes.to_numpy(dtype=float),
        "B": np.hstack(
            [classes.to_numpy(dtype=float), early.to_numpy(dtype=float), onset.to_numpy()]
        ),
        "C": np.hstack([early.to_numpy(dtype=float), onset.to_numpy()]),
    }


def oof_scores(x: np.ndarray, y: np.ndarray, days: np.ndarray, n_splits: int = 6) -> np.ndarray:
    """Pooled out-of-fold predicted probabilities, folds grouped by day."""
    scores = np.full(len(y), np.nan)
    splitter = GroupKFold(n_splits=n_splits)
    for train, test in splitter.split(x, y, groups=days):
        scaler = StandardScaler().fit(x[train])
        model = LogisticRegression(max_iter=2000, C=1.0)
        model.fit(scaler.transform(x[train]), y[train])
        scores[test] = model.predict_proba(scaler.transform(x[test]))[:, 1]
    return scores


def day_bootstrap_delta(
    d: pd.DataFrame, score_b: np.ndarray, score_c: np.ndarray, rng: np.random.Generator
) -> tuple[float, float]:
    days = d["day"].to_numpy()
    uniq = np.unique(days)
    day_idx = {day: np.flatnonzero(days == day) for day in uniq}
    deltas = []
    y = d["outcome"].to_numpy()
    for _ in range(N_BOOT):
        picked = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([day_idx[day] for day in picked])
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(
            roc_auc_score(y[idx], score_b[idx]) - roc_auc_score(y[idx], score_c[idx])
        )
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi)


def run() -> dict:
    frames = pd.read_csv(FRAMES)
    events = pd.read_csv(EVENTS)
    rng = np.random.default_rng(SEED)
    report: dict = {"design": {"rmax_dom": RMAX_DOM, "post_min": POST_MIN, "windows": list(WINDOWS)}}
    for window in WINDOWS:
        d = build_event_rows(frames, events, window)
        y = d["outcome"].to_numpy()
        days = d["day"].to_numpy()
        mats = design_matrices(d)
        aucs = {}
        scores = {}
        for name, x in mats.items():
            s = oof_scores(x, y, days)
            scores[name] = s
            aucs[name] = float(roc_auc_score(y, s))
        lo, hi = day_bootstrap_delta(d, scores["B"], scores["C"], rng)
        base_rates = (
            d.groupby("dominant_substrate_type")["outcome"].agg(["mean", "size"]).round(3)
        )
        report[f"W{window}"] = {
            "n_events": int(len(d)),
            "base_rate": float(y.mean()),
            "auc_A_class_only": round(aucs["A"], 4),
            "auc_B_class_plus_early": round(aucs["B"], 4),
            "auc_C_early_only": round(aucs["C"], 4),
            "delta_auc_B_minus_C": round(aucs["B"] - aucs["C"], 4),
            "delta_ci95_day_bootstrap": [round(lo, 4), round(hi, 4)],
            "class_base_rates": {
                k: {"rate": float(v["mean"]), "n": int(v["size"])}
                for k, v in base_rates.iterrows()
            },
        }
    ci3 = report["W3"]["delta_ci95_day_bootstrap"]
    ci6 = report["W6"]["delta_ci95_day_bootstrap"]
    report["verdict"] = (
        "S6_SUPPORTED" if (ci3[0] > 0 and ci6[0] > 0) else "S6_NOT_SUPPORTED"
    )
    return report


def main() -> None:
    report = run()
    OUT.write_text(json.dumps(report, indent=2))
    json.dump(report, sys.stdout, indent=2)


if __name__ == "__main__":
    main()
