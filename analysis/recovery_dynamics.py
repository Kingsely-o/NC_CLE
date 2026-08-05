"""State-transition constraint, counterfactual matching, and recovery dynamics.

This analysis uses the fixed state space learned by ``run_state_pipeline.py``.
It does not rebuild CLEs or recluster frame states.  The goal is to test
whether event-specific road substrates constrain reachable congestion states,
whether those differences remain after matching events of similar scale, and
how recovery differs after the peak.
"""
from __future__ import annotations

import os

import argparse
import json
import math
import pathlib
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cle import paths


TYPE_ORDER = ["grid_like", "linear_corridor", "radial", "tributary", "organic", "mixed_chaotic"]
if os.environ.get("SUBSTRATE_SCHEME", "six") == "four":
    TYPE_ORDER = ["grid_like", "linear_corridor", "organic", "mixed_chaotic"]
TYPE_LABELS = {
    "grid_like": "Grid-like",
    "linear_corridor": "Linear corridor",
    "radial": "Radial",
    "tributary": "Tributary",
    "organic": "Organic",
    "mixed_chaotic": "Mixed/chaotic",
}
TYPE_COLORS = {
    "grid_like": "#15803d",
    "linear_corridor": "#ea580c",
    "radial": "#7c3aed",
    "tributary": "#2563eb",
    "organic": "#8b5a2b",
    "mixed_chaotic": "#6b7280",
}
FRAME_MINUTES = 5.0
PHASES = ["growth", "recovery", "all"]
SEVERE_STATES: set = set()  # top-2 states by normalized load; assigned in main()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-out", type=pathlib.Path,
                        default=paths.STATE_DIR)
    parser.add_argument("--out", type=pathlib.Path, default=paths.DOWNSTREAM_DIR / "recovery")
    parser.add_argument("--support-threshold", type=float, default=0.03)
    parser.add_argument("--edge-count-min", type=int, default=8)
    parser.add_argument("--edge-prob-min", type=float, default=0.05)
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def state_order(catalog: pd.DataFrame) -> list[str]:
    return catalog.sort_values("state_index")["state"].astype(str).tolist()


def entropy(prob: np.ndarray) -> float:
    prob = np.asarray(prob, dtype=float)
    prob = prob[prob > 0]
    if prob.size == 0:
        return 0.0
    return float(-(prob * np.log(prob)).sum())


def normalized_entropy(prob: np.ndarray) -> float:
    n = len(prob)
    if n <= 1:
        return 0.0
    return entropy(prob) / math.log(n)


def peak_period_from_ts(values: pd.Series) -> pd.Series:
    ts = pd.to_datetime(values, errors="coerce")
    hour = ts.dt.hour + ts.dt.minute / 60.0 + ts.dt.second / 3600.0
    out = pd.Series("other", index=values.index)
    out.loc[(hour >= 7.0) & (hour < 10.0)] = "am_peak"
    out.loc[(hour >= 17.0) & (hour < 20.0)] = "pm_peak"
    return out


def compute_event_outcomes(frames: pd.DataFrame, signatures: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    sig = signatures.set_index("event_id")
    rows = []
    for event_id, part in frames.sort_values(["event_id", "frame_index"]).groupby("event_id", sort=False):
        states = part["state"].astype(str).to_numpy()
        phases = part["phase"].astype(str).to_numpy()
        a = part["A"].to_numpy(float)
        severity = part["severity"].to_numpy(float)
        rel = part["relative_t"].to_numpy(float)
        if len(states) == 0:
            continue
        peak_i = int(np.argmax(a))
        pre = states[: peak_i + 1]
        post = states[peak_i:]
        post_phases = phases[peak_i:]
        first_post_s0 = np.where(post == "S0")[0]
        returned_after_peak = bool(first_post_s0.size > 0)
        if returned_after_peak:
            time_to_s0 = float(first_post_s0[0] * FRAME_MINUTES)
            censor_time = time_to_s0
        else:
            time_to_s0 = float("nan")
            censor_time = float(max(len(post) - 1, 0) * FRAME_MINUTES)

        def occ(seq: np.ndarray) -> np.ndarray:
            counts = np.asarray([(seq == state).sum() for state in order], dtype=float)
            return counts / max(float(counts.sum()), 1.0)

        pre_occ = occ(pre)
        post_occ = occ(post)
        row = {
            "event_id": event_id,
            "first_state": states[0],
            "peak_state": states[peak_i],
            "end_state": states[-1],
            "terminal_S0": bool(states[-1] == "S0"),
            "returned_to_S0_after_peak": returned_after_peak,
            "time_from_peak_to_first_S0_min": time_to_s0,
            "time_from_peak_censor_min": censor_time,
            "censored_no_return_to_S0": bool(not returned_after_peak),
            "post_peak_unique_active_states": int(len({s for s in post if s != "S0"})),
            "n_unique_active_states": int(len({s for s in states if s != "S0"})),
            "n_unique_states": int(len(set(states))),
            "path_irreversibility": float(0.5 * np.abs(pre_occ - post_occ).sum()),
            "time_to_peak_min": float(rel[peak_i] * FRAME_MINUTES),
            "recovery_duration_min": float((post_phases == "recovery").sum() * FRAME_MINUTES),
            "residual_duration_min": float((post_phases == "residual").sum() * FRAME_MINUTES),
            "max_A": float(np.nanmax(a)),
            "max_severity": float(np.nanmax(severity)),
            "mean_A": float(np.nanmean(a)),
            "severe_peak_state": bool(states[peak_i] in SEVERE_STATES),
        }
        for state in order:
            row[f"event_occ_{state}"] = float((states == state).mean())
            row[f"post_peak_occ_{state}"] = float((post == state).mean())
        if event_id in sig.index:
            src = sig.loc[event_id]
            for col in [
                "day",
                "start_ts",
                "peak_ts",
                "end_ts",
                "duration_min",
                "peak_cov_km",
                "n_snaps",
                "n_links_life",
                "dominant_substrate_type",
                "dominant_substrate_score",
                "dominant_score_margin",
                "low_support_type",
                "substrate_length_km",
                "rho_L",
                "rho_N",
                "alpha",
                "H_theta",
                "O",
                "E_long",
                "R_radial",
                "C_b",
                "tau_tree",
                "kappa",
            ]:
                row[col] = src[col]
            for typ in TYPE_ORDER:
                row[f"substrate_score_{typ}"] = float(src[f"substrate_score_{typ}"])
        rows.append(row)
    out = pd.DataFrame(rows)
    out["date"] = pd.to_datetime(out["day"], errors="coerce")
    out["is_weekend"] = out["date"].dt.weekday >= 5
    peak_ts = pd.to_datetime(out["peak_ts"], errors="coerce")
    out["peak_hour"] = peak_ts.dt.hour + peak_ts.dt.minute / 60.0 + peak_ts.dt.second / 3600.0
    out["peak_period"] = peak_period_from_ts(out["peak_ts"])
    return out


def transition_counts(frames: pd.DataFrame, order: list[str]) -> dict[tuple[str, str], np.ndarray]:
    idx = {state: i for i, state in enumerate(order)}
    counts: dict[tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros((len(order), len(order)), dtype=float))
    for event_id, part in frames.sort_values(["event_id", "frame_index"]).groupby("event_id", sort=False):
        typ = str(part["dominant_substrate_type"].iloc[0])
        states = part["state"].astype(str).to_numpy()
        phases = part["phase"].astype(str).to_numpy()
        for i in range(len(part) - 1):
            src = states[i]
            dst = states[i + 1]
            if src not in idx or dst not in idx:
                continue
            phase = phases[i]
            counts[(typ, phase)][idx[src], idx[dst]] += 1
            counts[(typ, "all")][idx[src], idx[dst]] += 1
    return counts


def constraint_summary(
    frames: pd.DataFrame,
    events: pd.DataFrame,
    counts: dict[tuple[str, str], np.ndarray],
    order: list[str],
    support_threshold: float,
    edge_count_min: int,
    edge_prob_min: float,
) -> pd.DataFrame:
    rows = []
    n_states = len(order)
    active_states = [s for s in order if s != "S0"]
    for typ in TYPE_ORDER:
        fpart = frames[frames["dominant_substrate_type"] == typ]
        epart = events[events["dominant_substrate_type"] == typ]
        occ = fpart["state"].value_counts(normalize=True).to_dict() if len(fpart) else {}
        p = np.asarray([occ.get(state, 0.0) for state in order], dtype=float)
        active_reachable = [state for state in active_states if occ.get(state, 0.0) >= support_threshold]
        state_constraint = 1.0 - len(active_reachable) / max(len(active_states), 1)
        row = {
            "substrate_type": typ,
            "n_events": int(len(epart)),
            "n_frames": int(len(fpart)),
            "reachable_active_states": " ".join(active_reachable),
            "n_reachable_active_states": int(len(active_reachable)),
            "active_state_constraint_index": float(state_constraint),
            "state_entropy_norm": normalized_entropy(p),
            "effective_state_count": float(math.exp(entropy(p))),
            "dominant_state": max(occ, key=occ.get) if occ else "",
            "terminal_S0_rate": float(epart["terminal_S0"].mean()) if len(epart) else float("nan"),
            "returned_to_S0_after_peak_rate": float(epart["returned_to_S0_after_peak"].mean()) if len(epart) else float("nan"),
            "median_recovery_duration_min": float(epart["recovery_duration_min"].median()) if len(epart) else float("nan"),
            "median_residual_duration_min": float(epart["residual_duration_min"].median()) if len(epart) else float("nan"),
        }
        for state in order:
            row[f"occupancy_{state}"] = float(occ.get(state, 0.0))
        for phase in PHASES:
            mat = counts.get((typ, phase), np.zeros((n_states, n_states), dtype=float))
            row_sums = mat.sum(axis=1, keepdims=True)
            prob = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0)
            mask = np.ones_like(mat, dtype=bool)
            np.fill_diagonal(mask, False)
            supported = (mat >= edge_count_min) & (prob >= edge_prob_min) & mask
            possible = n_states * (n_states - 1)
            density = float(supported.sum() / max(possible, 1))
            row[f"{phase}_supported_edge_count"] = int(supported.sum())
            row[f"{phase}_edge_density"] = density
            row[f"{phase}_transition_constraint_index"] = float(1.0 - density)
            if phase == "recovery":
                weights = mat.sum(axis=1)
                row[f"{phase}_direct_return_to_S0"] = float(np.average(prob[:, 0], weights=weights)) if weights.sum() else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_constraint_ci(
    frames: pd.DataFrame,
    events: pd.DataFrame,
    order: list[str],
    args: argparse.Namespace,
) -> pd.DataFrame:
    rng = np.random.default_rng(args.seed)
    rows = []
    idx = {state: i for i, state in enumerate(order)}
    n_states = len(order)
    active_denominator = max(len([s for s in order if s != "S0"]), 1)

    event_lookup = events.set_index("event_id")
    grouped_ids = {
        typ: events[events["dominant_substrate_type"] == typ]["event_id"].to_numpy(str)
        for typ in TYPE_ORDER
    }
    state_counts_by_event: dict[str, np.ndarray] = {}
    recovery_mats_by_event: dict[str, np.ndarray] = {}
    for event_id, part in frames.sort_values(["event_id", "frame_index"]).groupby("event_id", sort=False):
        event_key = str(event_id)
        states = part["state"].astype(str).to_numpy()
        phases = part["phase"].astype(str).to_numpy()
        state_counts = np.zeros(n_states, dtype=float)
        recovery_mat = np.zeros((n_states, n_states), dtype=float)
        for state in states:
            if state in idx:
                state_counts[idx[state]] += 1
        for i in range(len(states) - 1):
            if phases[i] != "recovery":
                continue
            src = states[i]
            dst = states[i + 1]
            if src in idx and dst in idx:
                recovery_mat[idx[src], idx[dst]] += 1
        state_counts_by_event[event_key] = state_counts
        recovery_mats_by_event[event_key] = recovery_mat

    def recovery_constraint(mat: np.ndarray) -> float:
        row_sums = mat.sum(axis=1, keepdims=True)
        prob = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0)
        mask = np.ones_like(mat, dtype=bool)
        np.fill_diagonal(mask, False)
        supported = (mat >= args.edge_count_min) & (prob >= args.edge_prob_min) & mask
        possible = n_states * (n_states - 1)
        return float(1.0 - supported.sum() / max(possible, 1))

    for typ, ids in grouped_ids.items():
        if len(ids) == 0:
            continue
        ids = np.asarray([event_id for event_id in ids if event_id in state_counts_by_event], dtype=str)
        if len(ids) == 0:
            continue
        state_stack = np.stack([state_counts_by_event[event_id] for event_id in ids], axis=0)
        recovery_stack = np.stack([recovery_mats_by_event[event_id] for event_id in ids], axis=0)
        terminal = event_lookup.loc[ids, "terminal_S0"].astype(float).to_numpy()
        stats = []
        for _ in range(args.bootstrap):
            take = rng.integers(0, len(ids), size=len(ids))
            state_counts = state_stack[take].sum(axis=0)
            prob = state_counts / max(float(state_counts.sum()), 1.0)
            active_support = prob[1:] >= args.support_threshold
            stats.append(
                {
                    "active_state_constraint_index": float(1.0 - active_support.sum() / active_denominator),
                    "recovery_transition_constraint_index": recovery_constraint(recovery_stack[take].sum(axis=0)),
                    "state_entropy_norm": normalized_entropy(prob),
                    "terminal_S0_rate": float(terminal[take].mean()),
                }
            )
        stat_df = pd.DataFrame(stats)
        for metric in stat_df.columns:
            rows.append(
                {
                    "substrate_type": typ,
                    "metric": metric,
                    "mean": float(stat_df[metric].mean()),
                    "ci025": float(stat_df[metric].quantile(0.025)),
                    "ci975": float(stat_df[metric].quantile(0.975)),
                    "n_events": int(len(ids)),
                }
            )
    return pd.DataFrame(rows)


def standardized_pair(a: pd.DataFrame, b: pd.DataFrame, covariates: list[str]) -> tuple[np.ndarray, np.ndarray]:
    vals = pd.concat([a[covariates], b[covariates]], ignore_index=True).astype(float)
    mu = vals.mean(axis=0).to_numpy(float)
    sd = vals.std(axis=0).replace(0, 1.0).to_numpy(float)
    return (a[covariates].to_numpy(float) - mu) / sd, (b[covariates].to_numpy(float) - mu) / sd


def mean_abs_smd(a: pd.DataFrame, b: pd.DataFrame, covariates: list[str]) -> float:
    vals = []
    for col in covariates:
        av = a[col].astype(float).to_numpy()
        bv = b[col].astype(float).to_numpy()
        pooled = math.sqrt((float(np.nanvar(av)) + float(np.nanvar(bv))) / 2.0)
        if pooled <= 1e-12:
            continue
        vals.append(abs(float(np.nanmean(av) - np.nanmean(bv))) / pooled)
    return float(np.mean(vals)) if vals else 0.0


def counterfactual_matching(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = events.copy()
    data["log_peak_cov"] = np.log1p(data["peak_cov_km"].astype(float))
    data["log_duration"] = np.log1p(data["duration_min"].astype(float))
    data["log_links"] = np.log1p(data["n_links_life"].astype(float))
    data["peak_hour_sin"] = np.sin(2 * np.pi * data["peak_hour"].astype(float) / 24.0)
    data["peak_hour_cos"] = np.cos(2 * np.pi * data["peak_hour"].astype(float) / 24.0)
    data["weekend_numeric"] = data["is_weekend"].astype(float)
    covariates = [
        "log_peak_cov",
        "log_duration",
        "max_severity",
        "max_A",
        "peak_hour_sin",
        "peak_hour_cos",
        "weekend_numeric",
    ]
    outcomes = [
        "terminal_S0",
        "returned_to_S0_after_peak",
        "recovery_duration_min",
        "residual_duration_min",
        "path_irreversibility",
        "post_peak_unique_active_states",
        "severe_peak_state",
    ]
    data = data.dropna(subset=covariates)
    rows = []
    match_rows = []
    for anchor_type in TYPE_ORDER:
        anchor = data[data["dominant_substrate_type"] == anchor_type].copy()
        if anchor.empty:
            continue
        for cf_type in TYPE_ORDER:
            if cf_type == anchor_type:
                continue
            comp = data[data["dominant_substrate_type"] == cf_type].copy()
            if comp.empty:
                continue
            xa, xb = standardized_pair(anchor, comp, covariates)
            nn = NearestNeighbors(n_neighbors=1, algorithm="auto")
            nn.fit(xb)
            dist, ind = nn.kneighbors(xa, return_distance=True)
            matched = comp.iloc[ind.ravel()].reset_index(drop=True)
            anchor_reset = anchor.reset_index(drop=True)
            pre_smd = mean_abs_smd(anchor, comp, covariates)
            post_smd = mean_abs_smd(anchor_reset, matched, covariates)
            row = {
                "anchor_type": anchor_type,
                "counterfactual_type": cf_type,
                "n_anchor_events": int(len(anchor_reset)),
                "n_counterfactual_pool": int(len(comp)),
                "mean_match_distance": float(dist.mean()),
                "median_match_distance": float(np.median(dist)),
                "share_distance_le_0p75": float((dist.ravel() <= 0.75).mean()),
                "pre_match_mean_abs_smd": pre_smd,
                "post_match_mean_abs_smd": post_smd,
                "match_quality_flag": bool(post_smd > 0.20 or float((dist.ravel() <= 0.75).mean()) < 0.60 or len(anchor_reset) < 30),
            }
            for outcome in outcomes:
                av = anchor_reset[outcome].astype(float).to_numpy()
                bv = matched[outcome].astype(float).to_numpy()
                row[f"anchor_mean_{outcome}"] = float(np.nanmean(av))
                row[f"counterfactual_mean_{outcome}"] = float(np.nanmean(bv))
                row[f"delta_counterfactual_minus_anchor_{outcome}"] = float(np.nanmean(bv) - np.nanmean(av))
            rows.append(row)
            sample = pd.DataFrame(
                {
                    "anchor_event_id": anchor_reset["event_id"],
                    "matched_event_id": matched["event_id"],
                    "anchor_type": anchor_type,
                    "counterfactual_type": cf_type,
                    "match_distance": dist.ravel(),
                }
            )
            match_rows.append(sample)
    return pd.DataFrame(rows), pd.concat(match_rows, ignore_index=True) if match_rows else pd.DataFrame()


def km_curve(events: pd.DataFrame, max_time: float | None = None) -> pd.DataFrame:
    rows = []
    if max_time is None:
        max_time = float(np.nanpercentile(events["time_from_peak_censor_min"], 95))
    grid = np.arange(0.0, max_time + FRAME_MINUTES, FRAME_MINUTES)
    for typ in TYPE_ORDER:
        part = events[events["dominant_substrate_type"] == typ]
        if part.empty:
            continue
        durations = part["time_from_peak_censor_min"].astype(float).to_numpy()
        returned = part["returned_to_S0_after_peak"].astype(bool).to_numpy()
        for t in grid:
            at_risk = durations >= t
            not_returned = (durations >= t) | (~returned)
            rows.append(
                {
                    "substrate_type": typ,
                    "minutes_after_peak": float(t),
                    "n_at_risk": int(at_risk.sum()),
                    "survival_not_returned_to_S0": float(not_returned.mean()),
                }
            )
    return pd.DataFrame(rows)


def recovery_summary(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for typ in TYPE_ORDER:
        part = events[events["dominant_substrate_type"] == typ]
        if part.empty:
            continue
        returned = part[part["returned_to_S0_after_peak"]]
        rows.append(
            {
                "substrate_type": typ,
                "n_events": int(len(part)),
                "terminal_S0_rate": float(part["terminal_S0"].mean()),
                "returned_to_S0_after_peak_rate": float(part["returned_to_S0_after_peak"].mean()),
                "censored_no_return_rate": float(part["censored_no_return_to_S0"].mean()),
                "median_time_to_first_S0_after_peak_min": float(returned["time_from_peak_to_first_S0_min"].median()) if len(returned) else float("nan"),
                "median_recovery_duration_min": float(part["recovery_duration_min"].median()),
                "median_residual_duration_min": float(part["residual_duration_min"].median()),
                "mean_path_irreversibility": float(part["path_irreversibility"].mean()),
                "mean_post_peak_unique_active_states": float(part["post_peak_unique_active_states"].mean()),
                "severe_peak_state_rate": float(part["severe_peak_state"].mean()),
                "median_peak_cov_km": float(part["peak_cov_km"].median()),
                "median_duration_min": float(part["duration_min"].median()),
            }
        )
    return pd.DataFrame(rows)


def type_xticks(ax: plt.Axes) -> None:
    ax.set_xticks(range(len(TYPE_ORDER)))
    ax.set_xticklabels([TYPE_LABELS[t] for t in TYPE_ORDER], rotation=35, ha="right", fontsize=7)


def plot_constraint(summary: pd.DataFrame, out_dir: pathlib.Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=220)
    colors = [TYPE_COLORS[t] for t in TYPE_ORDER]
    ordered = summary.set_index("substrate_type").reindex(TYPE_ORDER)
    x = np.arange(len(TYPE_ORDER))
    axes[0].bar(x, ordered["n_reachable_active_states"], color=colors)
    axes[0].set_title("Reachable active states")
    axes[0].set_ylabel("states with occupancy >= threshold")
    axes[1].bar(x - 0.18, ordered["growth_edge_density"], width=0.36, color="#111827", label="growth")
    axes[1].bar(x + 0.18, ordered["recovery_edge_density"], width=0.36, color="#dc2626", label="recovery")
    axes[1].set_title("Supported transition edge density")
    axes[1].legend(frameon=False, fontsize=7)
    axes[2].bar(x, ordered["state_entropy_norm"], color=colors)
    axes[2].set_title("State occupancy entropy")
    axes[2].set_ylabel("normalized entropy")
    for ax in axes:
        type_xticks(ax)
        ax.grid(axis="y", alpha=0.25)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "state_transition_constraint_summary.png", bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "state_transition_constraint_summary.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def heatmap(ax: plt.Axes, mat: np.ndarray, title: str, cmap: str = "coolwarm", center_zero: bool = True) -> None:
    if center_zero:
        vmax = max(float(np.nanmax(np.abs(mat))), 1e-9)
        im = ax.imshow(mat, cmap=cmap, vmin=-vmax, vmax=vmax)
    else:
        im = ax.imshow(mat, cmap=cmap)
    ax.set_title(title)
    labels = [TYPE_LABELS[t] for t in TYPE_ORDER]
    ax.set_xticks(range(len(TYPE_ORDER)), labels, rotation=35, ha="right", fontsize=7)
    ax.set_yticks(range(len(TYPE_ORDER)), labels, fontsize=7)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if i == j:
                continue
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="#111827")
    return im


def plot_counterfactual(match: pd.DataFrame, out_dir: pathlib.Path) -> None:
    idx = {t: i for i, t in enumerate(TYPE_ORDER)}
    mats = {
        "return": np.full((len(TYPE_ORDER), len(TYPE_ORDER)), np.nan),
        "residual": np.full((len(TYPE_ORDER), len(TYPE_ORDER)), np.nan),
        "balance": np.full((len(TYPE_ORDER), len(TYPE_ORDER)), np.nan),
    }
    for row in match.itertuples(index=False):
        i = idx[str(row.anchor_type)]
        j = idx[str(row.counterfactual_type)]
        mats["return"][i, j] = float(row.delta_counterfactual_minus_anchor_returned_to_S0_after_peak)
        mats["residual"][i, j] = float(row.delta_counterfactual_minus_anchor_residual_duration_min)
        mats["balance"][i, j] = float(row.post_match_mean_abs_smd)
    for mat in mats.values():
        np.fill_diagonal(mat, 0.0)
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4), dpi=220)
    im0 = heatmap(axes[0], mats["return"], "Counterfactual delta: return to S0")
    im1 = heatmap(axes[1], mats["residual"], "Counterfactual delta: residual minutes")
    im2 = heatmap(axes[2], mats["balance"], "Post-match covariate imbalance", cmap="viridis", center_zero=False)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "counterfactual_matching_summary.png", bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "counterfactual_matching_summary.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_recovery(summary: pd.DataFrame, survival: pd.DataFrame, out_dir: pathlib.Path) -> None:
    ordered = summary.set_index("substrate_type").reindex(TYPE_ORDER)
    colors = [TYPE_COLORS[t] for t in TYPE_ORDER]
    x = np.arange(len(TYPE_ORDER))
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=220)
    axes[0].bar(x, ordered["returned_to_S0_after_peak_rate"], color=colors)
    axes[0].set_title("Return to S0 after peak")
    axes[0].set_ylim(0, 1)
    axes[1].bar(x - 0.18, ordered["median_recovery_duration_min"], width=0.36, color="#dc2626", label="recovery")
    axes[1].bar(x + 0.18, ordered["median_residual_duration_min"], width=0.36, color="#6b7280", label="residual")
    axes[1].set_title("Median post-peak phase duration")
    axes[1].set_ylabel("minutes")
    axes[1].legend(frameon=False, fontsize=7)
    axes[2].bar(x, ordered["mean_path_irreversibility"], color=colors)
    axes[2].set_title("Formation-recovery path difference")
    for ax in axes:
        type_xticks(ax)
        ax.grid(axis="y", alpha=0.25)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "recovery_dynamics_summary.png", bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "recovery_dynamics_summary.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=220)
    for typ in TYPE_ORDER:
        part = survival[survival["substrate_type"] == typ]
        if part.empty:
            continue
        ax.plot(
            part["minutes_after_peak"],
            part["survival_not_returned_to_S0"],
            color=TYPE_COLORS[typ],
            lw=1.8,
            label=f"{TYPE_LABELS[typ]}",
        )
    ax.set_title("Persistence after peak: not yet returned to S0")
    ax.set_xlabel("minutes after peak")
    ax.set_ylabel("Pr(not returned to S0)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "recovery_time_to_s0_survival.png", bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / "recovery_time_to_s0_survival.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_memo(
    out_dir: pathlib.Path,
    constraint: pd.DataFrame,
    matching: pd.DataFrame,
    recovery: pd.DataFrame,
) -> None:
    most_constrained = constraint.sort_values("recovery_transition_constraint_index", ascending=False).head(3)
    low_return = recovery.sort_values("returned_to_S0_after_peak_rate").head(3)
    high_quality = matching[~matching["match_quality_flag"]].copy()
    if len(high_quality):
        strongest = high_quality.reindex(
            high_quality["delta_counterfactual_minus_anchor_returned_to_S0_after_peak"].abs().sort_values(ascending=False).index
        ).head(5)
    else:
        strongest = matching.head(0)
    lines = [
        "# State Transition Constraint, Counterfactual Matching, and Recovery Dynamics",
        "",
        "## Purpose",
        "",
        "This package tests whether fixed road-substrate morphology constrains congestion state pathways after CLEs have already been detected and frame states have already been learned.",
        "",
        "## 1. State Transition Constraint",
        "",
        "Constraint is measured as restricted state reachability and sparse supported transition edges. A high transition-constraint index means a substrate uses fewer state-to-state pathways under the same learned S0-S7 state space.",
        "",
        "Most constrained recovery transition types in this run:",
    ]
    for row in most_constrained.itertuples(index=False):
        lines.append(
            f"- `{row.substrate_type}`: recovery constraint={row.recovery_transition_constraint_index:.3f}, "
            f"reachable active states={row.n_reachable_active_states}, entropy={row.state_entropy_norm:.3f}"
        )
    lines.extend(
        [
            "",
            "## 2. Counterfactual Matching",
            "",
            "Each event in one substrate type is matched to its nearest event in another type using log peak coverage, log duration, max severity, max A, peak-hour sine/cosine, and weekend indicator. The matched deltas estimate whether recovery outcomes would differ under a different substrate distribution, conditional on comparable event scale and timing.",
            "",
            "Largest high-quality matched deltas for return-to-S0:",
        ]
    )
    for row in strongest.itertuples(index=False):
        lines.append(
            f"- `{row.anchor_type}` -> `{row.counterfactual_type}`: "
            f"delta return-S0={row.delta_counterfactual_minus_anchor_returned_to_S0_after_peak:.3f}, "
            f"delta residual={row.delta_counterfactual_minus_anchor_residual_duration_min:.1f} min, "
            f"post-match SMD={row.post_match_mean_abs_smd:.3f}"
        )
    lines.extend(["", "## 3. Recovery Dynamics", "", "Lowest return-to-S0 after peak:"])
    for row in low_return.itertuples(index=False):
        lines.append(
            f"- `{row.substrate_type}`: return-S0={row.returned_to_S0_after_peak_rate:.3f}, "
            f"median recovery={row.median_recovery_duration_min:.1f} min, "
            f"median residual={row.median_residual_duration_min:.1f} min"
        )
    lines.extend(
        [
            "",
            "## Recommended Next Step",
            "",
            "Use this as a screening package. The next paper-grade step is a regression or doubly robust model with event day/time fixed effects and continuous substrate scores, using these tables as the interpretable descriptive layer.",
            "",
        ]
    )
    (out_dir / "state_transition_constraint_counterfactual_recovery_memo.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    signatures = pd.read_csv(args.state_out / "event_substrate_signatures.csv")
    frames = pd.read_csv(args.state_out / "frame_state_table.csv.gz")
    catalog = pd.read_csv(args.state_out / "state_catalog.csv")
    order = state_order(catalog)
    loads = (catalog.set_index("state")["A_norm"] + catalog.set_index("state")["severity_norm"])
    global SEVERE_STATES
    SEVERE_STATES = set(loads.sort_values(ascending=False).head(2).index)
    events = compute_event_outcomes(frames, signatures, order)
    counts = transition_counts(frames, order)
    constraint = constraint_summary(
        frames,
        events,
        counts,
        order,
        args.support_threshold,
        args.edge_count_min,
        args.edge_prob_min,
    )
    ci = bootstrap_constraint_ci(frames, events, order, args)
    matching, match_pairs = counterfactual_matching(events)
    recovery = recovery_summary(events)
    survival = km_curve(events)

    events.to_csv(args.out / "recovery_event_outcomes.csv", index=False)
    constraint.to_csv(args.out / "state_transition_constraint_by_substrate.csv", index=False)
    ci.to_csv(args.out / "state_transition_constraint_bootstrap_ci.csv", index=False)
    matching.to_csv(args.out / "counterfactual_pairwise_matching.csv", index=False)
    match_pairs.to_csv(args.out / "counterfactual_matched_event_pairs.csv", index=False)
    recovery.to_csv(args.out / "recovery_dynamics_by_substrate.csv", index=False)
    survival.to_csv(args.out / "recovery_time_to_s0_survival.csv", index=False)

    plot_constraint(constraint, args.out)
    plot_counterfactual(matching, args.out)
    plot_recovery(recovery, survival, args.out)
    write_memo(args.out, constraint, matching, recovery)

    manifest = {
        "state_out": str(args.state_out),
        "out": str(args.out),
        "n_events": int(len(events)),
        "n_frame_states": int(len(frames)),
        "state_order": order,
        "substrate_types": TYPE_ORDER,
        "constraint_parameters": {
            "support_threshold": args.support_threshold,
            "edge_count_min": args.edge_count_min,
            "edge_prob_min": args.edge_prob_min,
            "bootstrap": args.bootstrap,
            "seed": args.seed,
        },
        "outputs": [
            "recovery_event_outcomes.csv",
            "state_transition_constraint_by_substrate.csv",
            "state_transition_constraint_bootstrap_ci.csv",
            "counterfactual_pairwise_matching.csv",
            "counterfactual_matched_event_pairs.csv",
            "recovery_dynamics_by_substrate.csv",
            "recovery_time_to_s0_survival.csv",
            "state_transition_constraint_summary.png",
            "state_transition_constraint_summary.pdf",
            "counterfactual_matching_summary.png",
            "counterfactual_matching_summary.pdf",
            "recovery_dynamics_summary.png",
            "recovery_dynamics_summary.pdf",
            "recovery_time_to_s0_survival.png",
            "recovery_time_to_s0_survival.pdf",
            "state_transition_constraint_counterfactual_recovery_memo.md",
        ],
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "n_events": len(events), "n_frame_states": len(frames)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
