#!/bin/bash
# Current manuscript Fig. 6 / Supplementary Note 8, from externally supplied processed inputs.
# NJOBS=4; PY=python; SKIP_SENS=1 explicitly omits alternative-network diagnostics.
# K_SENSITIVITY=1 or EXTRA_DIAGNOSTICS=1 enables additional, unnumbered analyses.
set -eo pipefail
cd "$(dirname "$0")"
unset CLE100_VARIANT CLE100_NCITY FIG78_VARIANT FIG78_NCITY
NJOBS=${NJOBS:-4}
export PY=${PY:-python} SKIP_SENS=${SKIP_SENS:-0}
export K_SENSITIVITY=${K_SENSITIVITY:-0} EXTRA_DIAGNOSTICS=${EXTRA_DIAGNOSTICS:-0}
CITIES_CSV=$("$PY" data_requirements.py --city-list)
tail -n +2 "$CITIES_CSV" | cut -d, -f1 | xargs -P "$NJOBS" -I{} bash percity.sh {}
export NJOBS
bash aggregate.sh
