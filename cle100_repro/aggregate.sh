#!/bin/bash
# Aggregate current-paper coverage and draw Fig. 6. Requires completed per-city stages.
set -eo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
NJOBS=${NJOBS:-4}
export PY MPLBACKEND=Agg PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
unset CLE100_VARIANT CLE100_NCITY FIG78_VARIANT FIG78_NCITY
CITIES_CSV=$("$PY" data_requirements.py --city-list)
mkdir -p logs
"$PY" s4_aggregate.py > logs/s4_aggregate.log
"$PY" fig6.py > logs/fig6.log
if [ "${SKIP_SENS:-0}" != 1 ]; then
  CLE100_VARIANT=skel "$PY" s4_aggregate.py > logs/s4_aggregate_skel.log
  "$PY" compare_variants.py > logs/compare_variants.log
fi
CHECK_ARGS=()
if [ "${SKIP_SENS:-0}" = 1 ]; then CHECK_ARGS+=(--skip-sensitivity); fi
if [ "${K_SENSITIVITY:-0}" = 1 ]; then
  "$PY" s6f_k_sensitivity_facts.py > logs/s6f.log
  "$PY" figS_k_sensitivity.py > logs/figS.log
  CHECK_ARGS+=(--with-k-sensitivity)
fi
if [ "${EXTRA_DIAGNOSTICS:-0}" = 1 ]; then
  tail -n +2 "$CITIES_CSV" | cut -d, -f1 | xargs -P "$NJOBS" -I{} sh -c \
    '"$PY" -u s6b_tercile_matrix.py --city "$1" > "logs/s6b_$1.log" 2>&1 || exit 255' _ {}
  "$PY" s6_aggregate.py > logs/s6_aggregate.log
  "$PY" s6e_figure_facts.py > logs/s6e.log
fi
"$PY" check_reproduction.py "${CHECK_ARGS[@]}"
