#!/bin/bash
# Reproduce the 100-city analysis from the processed CLE data in data/.
#   NJOBS=4      cities processed in parallel
#   PY=python    Python interpreter with the packages in requirements.txt
#   SKIP_SENS=1  skip the skeleton-network sensitivity (Supplementary Table 8)
set -eo pipefail
cd "$(dirname "$0")"
unset FIG78_VARIANT FIG78_NCITY
NJOBS=${NJOBS:-4}
export PY=${PY:-python} SKIP_SENS=${SKIP_SENS:-0}
CITIES_CSV=$("$PY" data_requirements.py --city-list)
tail -n +2 "$CITIES_CSV" | cut -d, -f1 | xargs -P "$NJOBS" -I{} bash percity.sh {}
export NJOBS
bash aggregate.sh
