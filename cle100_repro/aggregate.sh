#!/bin/bash
# Aggregate the per-city results, draw Fig. 6, write Supplementary Table 6 and
# compare everything with reference/. Requires completed per-city stages.
set -eo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export PY MPLBACKEND=Agg PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUTF8=1
mkdir -p logs
"$PY" s4_aggregate.py > logs/s4_aggregate.log
"$PY" fig6.py > logs/fig6.log
"$PY" check_reproduction.py
