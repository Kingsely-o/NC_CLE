#!/bin/bash
# Per-city steps for one city: states (S2), city metrics (S3) and the event-level
# phase index (S6). Usage: bash percity.sh <city_dir>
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
echo "done   $c"
