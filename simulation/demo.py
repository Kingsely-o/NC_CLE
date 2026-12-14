"""Run the Singapore analysis code on simulated events with a known answer.

    python -m simulation.demo              # JSON summary on standard output
    python -m simulation.demo --out DIR    # also write the simulated tables

Each step calls the function used by the manuscript's Singapore route:

1. active frames, 5th-95th percentile bounds, normalisation   cle.states
2. model-order sweep, K = 3..11, split-half ARI rule           cle.states.select_k
3. states at the adopted resolution                            cle.states.fit_states
4. life-cycle phases from the occupancy curve                  cle.phases.assign_phase
5. strictly adjacent transitions, I_asym on rows supported by both classes,
   within-class phase-label permutation baseline, and a day-blocked joint
   bootstrap of the corridor minus grid difference             cle.transitions

The planted answer (four states; formation-recovery dependence in corridor
events only) is used for scoring and never enters the analysis. The demo
exits with status 1 if any recovery check fails.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from cle.states import active_mask, fit_states, normalise, robust_bounds, select_k
from cle.phases import GROWTH_PHASES, assign_phase
from cle.transitions import (
    adjacent_steps,
    count_matrix,
    row_average_tv,
    state_order,
    supported_rows,
)
from simulation.generate import CLASSES, SimulationConfig, simulate

K_MIN, K_MAX = 3, 11  # the manuscript's candidate range
PLANTED_K = 4
PERMUTATION_DRAWS = 200  # as the Table 2 baseline
BOOTSTRAP_DRAWS = 500  # as the Table 2 intervals
SEED = 42
MIN_STATE_ARI = 0.90
MIN_PURITY = 0.95
MAX_PLANTED_GAP = 0.02  # |recovered - planted I_asym| per class
LABEL = {"linear_corridor": "corridor", "grid_like": "grid"}


def learn_states(frames: pd.DataFrame) -> dict:
    """Sweep, adopt the planted resolution, and fit at the rule's choice."""
    mask = active_mask(frames)
    bounds = robust_bounds(frames[mask].reset_index(drop=True))
    with contextlib.redirect_stdout(sys.stderr):  # keep stdout pure JSON
        sweep, rule_k, rule = select_k(normalise(frames, bounds), mask, K_MIN, K_MAX)
    adopted, _ = fit_states(frames, PLANTED_K, bounds)
    at_rule_k, _ = fit_states(frames, rule_k, bounds)
    return {
        "mask": mask,
        "sweep": sweep,
        "rule_k": rule_k,
        "rule": rule,
        "adopted": assign_phase(adopted),
        "at_rule_k": at_rule_k,
    }


def state_scores(learned: dict) -> dict:
    """Agreement of the fitted states with the planted ones."""
    mask = learned["mask"]
    adopted = learned["adopted"][mask]
    planted = adopted["planted_state"].to_numpy()
    fitted = adopted["state"].to_numpy()
    expected = np.array([f"S{p + 1}" for p in planted])
    finer = learned["at_rule_k"][mask]
    shares = pd.crosstab(finer["state"], finer["planted_state"])
    purity = (shares.max(axis=1) / shares.sum(axis=1)).min()
    growth = adopted["phase"].isin(GROWTH_PHASES).to_numpy()
    return {
        "ari_vs_planted": adjusted_rand_score(planted, fitted),
        "label_agreement": float(np.mean(fitted == expected)),
        "min_purity_at_rule_k": float(purity),
        "phase_agreement": float(
            np.mean(growth == adopted["planted_growth"].to_numpy())
        ),
    }


def planted_view(frames: pd.DataFrame) -> pd.DataFrame:
    """The same frames carrying the planted states and phases instead."""
    state = np.where(
        frames["planted_state"] < 0,
        "S0",
        "S" + (frames["planted_state"] + 1).astype(str),
    )
    phase = np.where(frames["planted_growth"], "growth", "recovery")
    return frames.assign(state=state, phase=phase)


def step_arrays(frames: pd.DataFrame, k: int) -> dict:
    """Strictly adjacent steps as index arrays."""
    steps = adjacent_steps(frames)
    index = {s: i for i, s in enumerate(state_order(k))}
    return {
        "src": steps["state"].map(index).to_numpy(int),
        "dst": steps["next_state"].map(index).to_numpy(int),
        "growth": steps["is_growth"].to_numpy(bool),
        "klass": steps["dominant_substrate_type"].to_numpy(str),
        "day": steps["day"].to_numpy(str),
    }


def matrices(
    steps: dict, keep: np.ndarray, growth: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray]:
    return (
        count_matrix(steps["src"], steps["dst"], keep & growth, n),
        count_matrix(steps["src"], steps["dst"], keep & ~growth, n),
    )


def common_rows(steps: dict, n: int) -> list[int]:
    """Source states supported in both phases by every class."""
    per_class = [
        set(supported_rows(*matrices(steps, steps["klass"] == c, steps["growth"], n)))
        for c in CLASSES
    ]
    return sorted(set.intersection(*per_class))


def class_index(steps: dict, rows: list[int], n: int, rng: np.random.Generator) -> dict:
    """I_asym, permutation baseline and excess for each class."""
    out = {}
    for klass in CLASSES:
        keep = steps["klass"] == klass
        observed = row_average_tv(*matrices(steps, keep, steps["growth"], n), rows)
        null = []
        for _ in range(PERMUTATION_DRAWS):
            shuffled = steps["growth"].copy()
            shuffled[keep] = rng.permutation(shuffled[keep])
            null.append(row_average_tv(*matrices(steps, keep, shuffled, n), rows))
        out[LABEL[klass]] = {
            "I_asym": observed,
            "baseline": float(np.mean(null)),
            "excess": observed - float(np.mean(null)),
            "n_transitions": int(keep.sum()),
        }
    return out


def difference_interval(
    steps: dict, rows: list[int], n: int, rng: np.random.Generator
) -> list[float]:
    """Joint day bootstrap of corridor minus grid on the common rows."""
    days = np.unique(steps["day"])
    position = {d: np.flatnonzero(steps["day"] == d) for d in days}
    draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        pick = np.concatenate(
            [position[d] for d in rng.choice(days, len(days), replace=True)]
        )
        sample = {key: value[pick] for key, value in steps.items()}
        values = [
            row_average_tv(
                *matrices(sample, sample["klass"] == c, sample["growth"], n), rows
            )
            for c in CLASSES
        ]
        draws.append(values[0] - values[1])
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def phase_dependence(adopted: pd.DataFrame) -> dict:
    """Recovered and planted phase dependence by class."""
    n = PLANTED_K + 1
    rng = np.random.default_rng(SEED)
    steps = step_arrays(adopted, PLANTED_K)
    rows = common_rows(steps, n)
    recovered = class_index(steps, rows, n, rng)
    planted_steps = step_arrays(planted_view(adopted), PLANTED_K)
    for klass in CLASSES:
        keep = planted_steps["klass"] == klass
        recovered[LABEL[klass]]["planted_I_asym"] = row_average_tv(
            *matrices(planted_steps, keep, planted_steps["growth"], n), rows
        )
    corridor, grid = recovered["corridor"], recovered["grid"]
    return {
        "common_rows": [state_order(PLANTED_K)[i] for i in rows],
        "classes": recovered,
        "corridor_minus_grid": {
            "estimate": corridor["I_asym"] - grid["I_asym"],
            "ci95": difference_interval(steps, rows, n, rng),
            "planted": corridor["planted_I_asym"] - grid["planted_I_asym"],
        },
    }


def rounded(value, digits: int = 4):
    """Round every float in a nested structure, for stable output."""
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v, digits) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits)
    return value


def summarise(
    frames: pd.DataFrame,
    config: SimulationConfig,
    learned: dict,
    scores: dict,
    dynamics: dict,
) -> dict:
    sweep = learned["sweep"][["K", "bootstrap_ari", "min_support"]]
    sweep = sweep.rename(columns={"bootstrap_ari": "split_half_ari"})
    gaps = [
        abs(c["I_asym"] - c["planted_I_asym"]) for c in dynamics["classes"].values()
    ]
    checks = {
        "states_recovered_at_planted_K": scores["ari_vs_planted"] >= MIN_STATE_ARI,
        "rule_K_subdivides_planted_states": scores["min_purity_at_rule_k"]
        >= MIN_PURITY,
        "I_asym_tracks_planted": max(gaps) <= MAX_PLANTED_GAP,
        "corridor_exceeds_grid": dynamics["corridor_minus_grid"]["ci95"][0] > 0,
    }
    return {
        "scope": "simulated corpus with a planted answer; tests the method, "
        "not the paper's estimates",
        "simulation": {
            "events": int(frames["event_id"].nunique()),
            "frames": int(len(frames)),
            "active_frames": int(learned["mask"].sum()),
            "classes": list(CLASSES),
            "planted_K": PLANTED_K,
            "seed": config.seed,
            "noise_share": config.noise_share,
        },
        "model_order": {
            "sweep": rounded(sweep.to_dict("records"), 3),
            "rule_selected_K": learned["rule_k"],
            "rule": learned["rule"],
            "adopted_K": PLANTED_K,
        },
        "states": rounded(scores),
        "phase_dependence": rounded(dynamics),
        "checks": {k: bool(v) for k, v in checks.items()},
    }


def write_tables(
    out: pathlib.Path, frames: pd.DataFrame, adopted: pd.DataFrame, result: dict
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "simulated_frames.csv.gz", "wt", newline="") as handle:
        frames.to_csv(handle, index=False)
    with gzip.open(out / "frame_state_table.csv.gz", "wt", newline="") as handle:
        adopted.to_csv(handle, index=False)
    (out / "simulation_demo.json").write_text(json.dumps(result, indent=2) + "\n")


def run(config: SimulationConfig = SimulationConfig()) -> tuple[dict, dict]:
    frames = simulate(config)
    learned = learn_states(frames)
    scores = state_scores(learned)
    dynamics = phase_dependence(learned["adopted"])
    return summarise(frames, config, learned, scores, dynamics), {
        "frames": frames,
        "adopted": learned["adopted"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="also write the simulated and labelled tables here",
    )
    arguments = parser.parse_args()
    start = time.perf_counter()
    result, tables = run()
    if arguments.out is not None:
        write_tables(arguments.out, tables["frames"], tables["adopted"], result)
    print(json.dumps(result, indent=2))
    print(f"finished in {time.perf_counter() - start:.1f} s", file=sys.stderr)
    if not all(result["checks"].values()):
        failed = [k for k, v in result["checks"].items() if not v]
        print(f"FAILED checks: {', '.join(failed)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
