#!/bin/bash
# Manuscript Fig. 6, Supplementary Note 8 and Supplementary Table 6 from the
# externally supplied processed inputs (CLE100_DATA_ROOT). NJOBS=4; PY=python.
set -eo pipefail
cd "$(dirname "$0")"
NJOBS=${NJOBS:-4}
export PY=${PY:-python}
CITIES_CSV=$("$PY" data_requirements.py --city-list)
tail -n +2 "$CITIES_CSV" | cut -d, -f1 | xargs -P "$NJOBS" -I{} bash percity.sh {}
bash aggregate.sh
