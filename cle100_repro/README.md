# 100-city analysis (Fig. 6, Supplementary Note 8, Supplementary Table 6)

The analysis covers 100 external cities during 2–8 February 2026. States are learned
independently in each city. Singapore is a separate reference and enters no external-city
statistic. The workflow starts from processed event frames and measured local road networks;
it does not reconstruct events from provider observations.

| Manuscript item | Entry point | Output |
|---|---|---|
| Fig. 6a–c: coverage, local meshedness, selected K, class shares | `s2_states.py`, `s3_metrics.py`, `s4_aggregate.py`, `fig6.py` | `out/cities_summary.csv`, `figs/fig6.{pdf,png,svg}` |
| Fig. 6d: event-level phase index by network class | `s6_event_iasym.py`, `fig6.py` | `out/fig6d_class_summary.csv` |
| Results counts, class shares, city-level group shares and rank correlations; Supplementary Note 8 counts | `s4_aggregate.py` | `out/summary.json` (`results_text` holds the city-level summaries) |
| Supplementary Table 6 | `s4_aggregate.py` | `out/supplementary_table6.csv` |
| Singapore reference column in Fig. 6 | `singapore_ref.py` | values checked by `singapore/check_reproduction.py` |

## Install and inspect the examples

```bash
python -m pip install -r cle100_repro/requirements.txt
python cle100_repro/demo.py
```

The demo reads the two bundled examples (Chicago and Paris, ten complete events each, 120
active frames), reports their schemas and six descriptors, and previews the ordered
state-model inputs. It does not fit city states or estimate any manuscript result.

## Full run with the complete inputs

From the repository root:

```bash
export CLE100_DATA_ROOT=/absolute/path/to/cle100-data
PY=python NJOBS=4 bash cle100_repro/run_all.sh
```

The data directory must contain `cities100.csv` and 100 city files in each of `frames/` and
`substrate/`. Every entry point first checks the 201 SHA-256 hashes in
`data/full_input_manifest.json`. The run fits states, computes city summaries and event
indices, aggregates, draws Fig. 6, writes Supplementary Table 6 and finally runs
`check_reproduction.py`, which compares every table and JSON value with `reference/`
(rtol 1e-6, atol 1e-9) and the Fig. 6 PNG pixel by pixel. `--numerical-only` skips the PNG
comparison; font availability can change pixels without changing numbers.

Generated files go to `work/states/`, `out/`, `figs/` and `logs/`, which Git ignores.
`NJOBS` sets the number of cities processed in parallel. Bash and xargs are required. On a
PBS cluster, adapt `pbs/percity_array.pbs`, then run `bash aggregate.sh` when every city has
finished.

## Inputs and measurement conventions

| File | Contents |
|---|---|
| `cities100.csv` | City identifier and name, provider (`korea` denotes Kakao), coordinates, spatial resolution (m) |
| `frames/CITY.parquet` | One row per retained active frame: event keys, frame index and minute, area, component count, solidity, elongation, branchiness, holes, largest-component share, active-frame count |
| `substrate/CITY.parquet` | One row per event: network template, local meshedness `alpha`, opaque 2 km site code |
| `data/regions.csv` | Region of each city, used only to group the rows of Supplementary Table 6 |

The complete inputs contain 100,737 retained events and 2,192,454 active frames. Events have
at least six active frames and passed the upstream quality screening. Network classes and
meshedness are precomputed upstream: the class from a 1 km disc centred on the area-weighted
congestion centroid at the first active frame (five canonical templates; Mixed when the
top-two margin is below 0.03), and meshedness from a 2 km onset-centred disc, undefined below
three junctions. Thresholds and seeds are in `config.py`.

State learning uses the six descriptors, each normalised within city by the active-frame
5th–95th percentiles and clipped to [0, 1]. Extent is the log of the congested area, and
fragmentation, elongation and loopiness are also log-transformed (`s2_states.descriptors`).
For K = 3–8, MiniBatchKMeans uses five initialisations and batch size 2,048; split-half
stability is the median ARI of five random frame splits. The largest K with ARI ≥ 0.75 and
minimum cluster share ≥ 0.005 is selected, otherwise the K with the highest ARI (fallback).
Cities with fewer than 2,000 active frames have no state model: 97 cities have one, and 16
use the fallback.

The event-level index (Fig. 6d) uses the city's selected K. Within an event's active-index
range, indices without a retained active state are S0; a birth transition opens formation and
a dissolution transition closes recovery; self-transitions are kept; the first frame of
maximum extent ends formation. A source state enters when it occurs at least once in each
phase, and rows are averaged without weights. 98,011 classified events from 97 cities have a
defined index; 2,716 classified events do not.

Cities in Fig. 6b,c are ordered by median meshedness, then upper quartile, decreasing zero
fraction and city name. Group shares in `results_text` give each city equal weight;
`class_share_pooled` pools events.
