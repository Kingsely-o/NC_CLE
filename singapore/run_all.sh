#!/usr/bin/env bash
# Full analysis requires the separately supplied 103-day derived data.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
DATA_ROOT=${SINGAPORE_DATA_ROOT:-"$ROOT/singapore/data"}
for relative in state/frame_state_table.csv.gz state/frame_features.csv.gz \
    state/event_substrate_signatures.csv state/state_catalog.csv \
    state/k_selection.csv state/transition_probabilities.csv \
    onset_windows/onset_window_signatures.csv; do
    if [[ ! -f "$DATA_ROOT/$relative" ]]; then
        echo "Full Singapore data are external. Missing: $DATA_ROOT/$relative" >&2
        echo "Set SINGAPORE_DATA_ROOT to the full data folder containing state/ and onset_windows/." >&2
        echo "For the packaged ten-event example, run: python -m singapore.demo" >&2
        exit 1
    fi
done
export CLE_STATE="$DATA_ROOT/state"
export CLE_INPUT="$CLE_STATE"
export CLE_OUT="$ROOT/singapore/output"
export CLE_FIGURES="$CLE_OUT/figures"
export CLE_FRAME_MINUTES=5 CLE_CELL_SIZE=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=${PYTHON:-python}
MODE=${1:-all}
case "$MODE" in all|--analysis-only|--figures-only) ;; *)
    echo "Usage: bash singapore/run_all.sh [--analysis-only|--figures-only]" >&2; exit 2 ;;
esac
"$PY" -m singapore.check_reproduction --verify-inputs-only --data-root "$DATA_ROOT"
mkdir -p "$CLE_OUT/onset_windows" "$CLE_FIGURES"
cp "$DATA_ROOT/onset_windows/onset_window_signatures.csv" "$CLE_OUT/onset_windows/"
if [[ "$MODE" != --figures-only ]]; then
    for module in dynamics_contrasts dwell_asymmetry recovery_dynamics \
        spatial_and_size exogenous_window occupancy_control occupancy_matching \
        dominance_on_discs structural_diagnostic_probe asymmetry_class_contrasts \
        glm_robustness exposure_adjustment regime_dominance_tests clearance_models; do
        echo "Running analysis.$module"
        "$PY" -m "analysis.$module"
    done
    "$PY" -m figures.table_irreversibility
fi
if [[ "$MODE" != --analysis-only ]]; then
    "$PY" paper_figures/fig3_state_dynamics.py
    "$PY" paper_figures/fig4_network_configuration.py
    "$PY" paper_figures/fig5_regime_pathways.py
    "$PY" -m singapore.supplementary_figures
fi
echo "Singapore analysis commands finished. Run python -m singapore.check_reproduction for strict numerical acceptance."
