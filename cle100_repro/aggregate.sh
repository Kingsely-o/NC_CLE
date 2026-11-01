#!/bin/bash
# City-level aggregation, the numbers of Supplementary Note 9, the two figures
# and the reproduction check. Run after percity.sh has finished for all cities.
#   NJOBS=4  cities processed in parallel in the S6b step
set -eo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
NJOBS=${NJOBS:-4}
export PY MPLBACKEND=Agg PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset FIG78_VARIANT FIG78_NCITY
CITIES_CSV=$("$PY" data_requirements.py --city-list)
mkdir -p logs
$PY s4_aggregate.py > logs/s4_aggregate.log      # out/cities_summary.csv, summary.json, summary_sets.json
# S6b: matrix-level index by within-city meshedness tercile (needs cities_summary.csv)
tail -n +2 "$CITIES_CSV" | cut -d, -f1 | xargs -P "$NJOBS" -I{} sh -c \
  '$PY -u s6b_tercile_matrix.py --city "$1" > "logs/s6b_$1.log" 2>&1 || { echo "FAILED s6b $1"; exit 255; }' _ {}
$PY s6_aggregate.py > logs/s6_aggregate.log      # out/EVENT_IASYM.md, event_iasym_summary.json
$PY s6e_figure_facts.py > logs/s6e.log           # out/ALPHA_IASYM_FIGURE_FACTS.md (Fig 7a numbers)
$PY s6f_fig7b_facts.py > logs/s6f.log            # out/FIG7B_FACTS.md (Fig 7b counts)
$PY fig7.py > logs/fig7.log                      # figs/fig7.*  = manuscript Fig. 6
$PY fig8.py > logs/fig8.log                      # figs/fig8.*  = manuscript Fig. 7
if [ "${SKIP_SENS:-0}" != 1 ]; then
  FIG78_VARIANT=skel $PY s4_aggregate.py > logs/s4_aggregate_skel.log   # out_skel/
  $PY compare_variants.py > logs/compare_variants.log                    # out/COMPARISON.md (Supplementary Table 8)
fi
CHECK_ARGS=()
if [ "${SKIP_SENS:-0}" = 1 ]; then CHECK_ARGS+=(--skip-sensitivity); fi
$PY check_reproduction.py "${CHECK_ARGS[@]}"
