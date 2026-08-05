#!/usr/bin/env bash
# The full analysis, in dependency order. Run from the repository root with
# the CLE_* environment variables set (see README.md).
set -euo pipefail

PY=${PYTHON:-python}

LABELS="${CLE_OUT:-outputs}/substrate/event_substrate_labels.csv"

echo "=== substrate classification ==="
$PY -m analysis.classify_substrate

echo "=== state layer ==="
# Pass --k to build at a fixed resolution; without it the pre-registered
# rule selects one.
$PY -m analysis.learn_states --substrate-labels "$LABELS" "$@"

echo "=== main contrasts ==="
$PY -m analysis.dynamics_contrasts        # writes the event-level table
$PY -m analysis.dwell_asymmetry
$PY -m analysis.recovery_dynamics

echo "=== identification and robustness ==="
$PY -m analysis.occupancy_control
$PY -m analysis.occupancy_matching
$PY -m analysis.exposure_adjustment
$PY -m analysis.spatial_and_size
$PY -m analysis.exogenous_window
$PY -m analysis.dominance_on_discs
$PY -m analysis.structural_diagnostic_probe

echo "=== inference checks ==="
$PY -m analysis.asymmetry_class_contrasts
$PY -m analysis.glm_robustness
$PY -m analysis.regime_dominance_tests
$PY -m analysis.clearance_models

echo "=== model order ==="
$PY -m analysis.k_sweep
$PY -m analysis.model_order_battery
$PY -m analysis.algorithm_robustness

echo "=== figures ==="
$PY -m figures.fig_state_dynamics
$PY -m figures.fig_structural_contrast
$PY -m figures.fig_regime_pathways
$PY -m figures.fig_composition_and_regimes
$PY -m figures.fig_state_separation
$PY -m figures.fig_identification
$PY -m figures.fig_occupancy
$PY -m figures.table_irreversibility

echo "ALL DONE"
