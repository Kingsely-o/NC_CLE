#!/bin/bash
# Per-city steps for one city: states (S2), city metrics (S3), event-level
# phase dependence (S6), and the alternative-network sensitivity metrics (S3 with
# CLE100_VARIANT=skel; skipped when SKIP_SENS=1). Usage: bash percity.sh <city_dir>
cd "$(dirname "$0")" || exit 1
PY=${PY:-python}
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONUTF8=1
c="$1"
"$PY" data_requirements.py --city "$c" || exit 2
mkdir -p logs
: > "logs/$c.log"
run() { "$@" >> "logs/$c.log" 2>&1 || { echo "FAILED $c: $* (see logs/$c.log)"; exit 1; }; }
run "$PY" -u s2_states.py --city "$c"
run "$PY" -u s3_metrics.py --city "$c"
run "$PY" -u s6_event_iasym.py --city "$c"
if [ "${SKIP_SENS:-0}" != 1 ]; then run env CLE100_VARIANT=skel "$PY" -u s3_metrics.py --city "$c"; fi
echo "done   $c"
