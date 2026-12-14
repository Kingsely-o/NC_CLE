"""Run the Singapore analysis on a synthetic corpus, end to end.

    python -m simulation.run                    # about 2 minutes
    python -m simulation.run --out /tmp/sim     # elsewhere

Steps, each the module the full analysis uses (singapore/run_all.sh):

1. simulation.generate             synthetic input tables (8,941 events)
2. simulation.state_layer          state layer with the adopted K = 5 model
3. figures.table_irreversibility   Table 2
4. analysis.current_manuscript     descriptive comparisons (Results, Supplementary Notes)
5. analysis.dwell_asymmetry        Fig. 3 dwell, steps to S0 and I_asym
6. analysis.network_configuration  Fig. 4 data
7. analysis.k_sensitivity          Supplementary Fig. 3b data
8. figures.fig_state_separation    Supplementary Fig. 4

The outputs keep the names and folders of the full analysis. The run then
collects the numbers the manuscript reports into simulation_summary.json
and compares them with docs/expected_output/simulation_demo.json. The
numbers describe synthetic data; they show what the code computes, not the
Singapore results.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

from simulation.summary import compare, summarise

REPO = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "simulation" / "output"
EXPECTED = REPO / "docs" / "expected_output" / "simulation_demo.json"
STEPS = [
    ("simulation.state_layer", "state layer, adopted K = 5 model"),
    ("figures.table_irreversibility", "Table 2"),
    ("analysis.current_manuscript", "descriptive comparisons"),
    ("analysis.dwell_asymmetry", "Fig. 3 dwell and I_asym"),
    ("analysis.network_configuration", "Fig. 4 data"),
    ("analysis.k_sensitivity", "Supplementary Fig. 3b data"),
    ("figures.fig_state_separation", "Supplementary Fig. 4"),
]
SINGLE_THREAD = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def environment(out: pathlib.Path) -> dict[str, str]:
    """The variables singapore/run_all.sh sets, pointed at `out`."""
    state = out / "data" / "state"
    return {
        **os.environ,
        "CLE_INPUT": str(state),
        "CLE_STATE": str(state),
        "CLE_OUT": str(out / "results"),
        "CLE_FIGURES": str(out / "results" / "figures"),
        "CLE_FRAME_MINUTES": "5",
        "CLE_CELL_SIZE": "2",
        "PYTHONPATH": str(REPO),
        **dict.fromkeys(SINGLE_THREAD, "1"),
    }


def run_step(module: str, arguments: list[str], env: dict, logs: pathlib.Path) -> float:
    """Run one module, its output going to logs/<module>.log."""
    start = time.perf_counter()
    log = logs / f"{module}.log"
    with log.open("w") as handle:
        result = subprocess.run(
            [sys.executable, "-m", module, *arguments],
            cwd=REPO,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode:
        raise SystemExit(f"{module} failed (exit {result.returncode}); see {log}")
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=2026)
    arguments = parser.parse_args()
    out = arguments.out.resolve()
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = environment(out)
    total = time.perf_counter()

    seconds = run_step(
        "simulation.generate",
        ["--out", str(out / "data"), "--seed", str(arguments.seed)],
        env,
        logs,
    )
    print(f"[{seconds:5.1f} s] simulation.generate: synthetic inputs")
    windows = out / "results" / "onset_windows"
    windows.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "data" / "onset_windows" / "onset_window_signatures.csv", windows)
    for module, what in STEPS:
        seconds = run_step(module, [], env, logs)
        print(f"[{seconds:5.1f} s] {module}: {what}")

    summary = summarise(out, seed=arguments.seed)
    path = out / "simulation_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {path} ({time.perf_counter() - total:.0f} s in all)")
    if arguments.seed != 2026:
        return
    if not EXPECTED.exists():
        raise SystemExit(f"no expected output at {EXPECTED}")
    differences = compare(summary, json.loads(EXPECTED.read_text()))
    if differences:
        print("differs from docs/expected_output/simulation_demo.json:")
        print("\n".join(f"  {line}" for line in differences))
        raise SystemExit(1)
    print("matches docs/expected_output/simulation_demo.json")


if __name__ == "__main__":
    main()
