# 100-city congestion-morphology analysis: code and small examples

中文简述：公开版本提供百城分析代码、聚合参考结果和少量派生数据示例，不提供完整逐事件、逐帧数据。示例为芝加哥、巴黎各 10 个完整事件，共 120 帧，仅用于查看表结构、六个形态描述量及状态模型的有序输入；不拟合城市状态，也不能复现百城结论。安装依赖后，从仓库根目录运行 `python cle100_repro/demo.py`。完整分析需要在本地另行提供完整数据，并用 `CLE100_DATA_ROOT` 指定目录；入口会验证冻结的输入清单，拒绝将示例或其他子集作为完整分析。

This public module contains the code for the external-city analysis (100 cities,
2–8 February 2026) in "Road Network Morphology Shapes the Evolution of Urban Congestion".
The complete derived event tables are **not distributed in this repository**. Included are
two small examples, city metadata, a public basemap, aggregate reference tables, and reference
figures. With the externally supplied full inputs, the code produces the following outputs;
the supplied examples alone do not reproduce them.

| manuscript item | produced by | output |
|---|---|---|
| Fig. 6 (coverage, local network, class composition) | `fig7.py` | `figs/fig7.pdf/.png/.svg` |
| Fig. 7 (event-level phase dependence; K = 3–8 class comparisons) | `fig8.py` | `figs/fig8.pdf/.png` |
| Supplementary Table 7 (three within-city endpoints) | `s4_aggregate.py` | `out/summary.json`, `out/cities_summary.csv` |
| Supplementary Table 8 (alternative network representation, "Skeleton" rows; 90/80-city sets) | `s4_aggregate.py` (both networks) + `compare_variants.py` | `out/COMPARISON.md`, `out*/summary_sets.json` |
| Supplementary Note 9, event-level paragraph and Fig. 7a numbers | `s6_aggregate.py`, `s6e_figure_facts.py` | `out/EVENT_IASYM.md`, `out/ALPHA_IASYM_FIGURE_FACTS.md` |
| Supplementary Note 9, per-K counts and Fig. 7b | `s6f_fig7b_facts.py` | `out/FIG7B_FACTS.md` |

Script and figure file names keep the analysis repository's numbering (fig7 = manuscript Fig. 6,
fig8 = manuscript Fig. 7).

## Included example and analysis starting point

Install the fixed dependencies and inspect the example, from the repository root:

```bash
pip install -r cle100_repro/requirements.txt
python cle100_repro/demo.py
```

The demonstration reads six small Parquet files: three tables for each of Chicago and Paris,
with ten complete events and 60 frames per city. It prints their schemas, the six descriptors
calculated by the existing descriptor function, and a frame-ordered input preview. It does
not normalize a city, fit states, calculate paper estimates, or produce a reproduction pass.
See [the example description](examples/README.md) and its selection manifest.

The package starts after congestion events (CLEs) were reconstructed from the traffic-condition
observations and described frame by frame, and after each event's local road network was
measured (data sources: Supplementary Note 9). The original observations, event reconstruction,
and construction of the local-network tables are outside this module. The full analysis needs
the following externally supplied tables; their required file names and SHA-256 hashes are
recorded in `data/full_input_manifest.json`. That manifest contains metadata, not event rows.
See [the full-input requirements](data/README.md).

| file | rows | columns |
|---|---|---|
| `<data-root>/cities100.csv` | 100 cities | `city_dir`, `city_name`, `provider` (google, amap, korea = Kakao), `lat`, `lng` (4 decimals), `res_m` (spatial resolution, m); a metadata copy is included in `data/` |
| `<data-root>/frames/<city>.parquet` | one row per active frame (100,737 events, 2,192,454 frames) | `day`, `cles_id` (event key); `frame_idx`, `minute`; `area_km2`; `n_components`, `solidity`, `elong`, `branchy`, `n_holes`; `rmax` (largest-cluster share); `n_active` (event's active-frame count) |
| `<data-root>/substrate/<city>.parquet` | one row per retained event | `day`, `cles_id`; `template` (mapped to six classes by `config.CLASS_FROM_TEMPLATE`), `alpha` (planar meshedness in a 2 km disc at onset; empty with fewer than three junctions), `site` (opaque 2 km cell code, clustering unit) |
| `<data-root>/substrate_skel/<city>.parquet` | as above | alternative graph representation of the road network (Supplementary Table 8) |
| bundled `data/ne_110m_countries.geojson` | — | basemap for Fig. 6a (Natural Earth 1:110m, public domain); it remains separate from the external data root |

Retained events passed the event quality control and have at least 6 active frames.
Singapore values (`singapore_ref.py`) are taken from the LTA-based paper and enter no
100-city statistic.

## Full analysis with external data

```bash
CLE100_DATA_ROOT=/path/to/full/cle100-data NJOBS=8 bash cle100_repro/run_all.sh
```

Commands in this README assume the repository root. The scripts change to the module directory.
`CLE100_DATA_ROOT` defaults to the module's `data/`, which intentionally lacks the full tables.
Before scheduling any job, the full entry point checks all 301 required input files against
the frozen manifest. A missing file, a changed file, or an example subset fails with an explicit
message. `percity.sh` validates the selected city's original inputs; `aggregate.sh` validates
the full inputs. For these separately invoked scripts, retain the same `CLE100_DATA_ROOT`.

`run_all.sh` runs `percity.sh` for the 100 cities in parallel (`NJOBS` at a time) and then
`aggregate.sh`. On a PBS cluster, adapt `pbs/percity_array.pbs`, submit it, and run
`bash cle100_repro/aggregate.sh` with the external-data variable when the array has finished.
`SKIP_SENS=1` skips the alternative-network
sensitivity (about half of the per-city time). Per-city logs go to `logs/<city>.log`.

Runtime: 0.5–3 min per city on one core for `percity.sh` (about 2 h for all cities on one core;
about 15 min with `NJOBS=8`), then about 10 min for `aggregate.sh`. These are runtime estimates;
the delivered comparison results are stored in `reference/`.

| step | script | per | reads | writes |
|---|---|---|---|---|
| S2 states | `s2_states.py` | city | frames | `<data-root>/states/<city>.parquet`, `<city>_kselect.json` (K = 3–8 labels, selected K) |
| S3 metrics | `s3_metrics.py` | city | frames, substrate, states | `out/metrics/<city>.json` (dominance–meshedness effect, diversity ratio, phase contrast, per K) |
| S6 event-level index | `s6_event_iasym.py` | city | frames, substrate, states | `out/event_iasym/<city>.parquet` (event-level I_asym, permutation baseline) |
| S3 alternative network | `FIG78_VARIANT=skel s3_metrics.py` | city | frames, substrate_skel, states | `out_skel/metrics/<city>.json` |
| S4 aggregate | `s4_aggregate.py` | all | metrics | `out/cities_summary.csv`, `summary.json`, `summary_sets.json` |
| S6b tercile matrices | `s6b_tercile_matrix.py` | city (in `aggregate.sh`) | as S6, cities_summary | `out/tercile_matrix/<city>.json` |
| S6 aggregate | `s6_aggregate.py` | all | event_iasym, tercile_matrix | `out/EVENT_IASYM.md`, `event_iasym_*.{json,csv}` |
| figure facts | `s6e_figure_facts.py`, `s6f_fig7b_facts.py` | all | as above | `out/ALPHA_IASYM_FIGURE_FACTS.md`, `out/FIG7B_FACTS.md` |
| figures | `fig7.py`, `fig8.py` | all | cities_summary, metrics, event_iasym | `figs/` |
| sensitivity | `s4_aggregate.py` (skel), `compare_variants.py` | all | out, out_skel | `out/COMPARISON.md` |

Fixed settings (state rule, support thresholds, permutations, bootstrap draws, seeds) are in
`config.py`. All random steps are seeded. The checker tests numerical agreement at the
tolerances below; PNG equality additionally depends on the installed fonts and rendering libraries.

## Reproduction check

The historical 1 November 2026 macOS arm64 run used the full inputs held locally, before
the public data were reduced to examples. It completed all analysis and sensitivity steps, but both
the strict and numerical-only checks fail at the retained tolerance because of diversity-model
numerical differences; PNGs also differ. See [the validation report](VALIDATION.md) for exact
versions, runtime, unchanged classification counts, and discrepancies. This is not a claim of
complete numerical or pixel reproduction on that platform.

`python cle100_repro/check_reproduction.py` (run by `aggregate.sh`) compares fresh full-run outputs with the
delivered results in `reference/`: the two PNG figures pixel by pixel, tables and JSON value by value
(relative tolerance 1e-6, absolute tolerance 1e-9), and Markdown text exactly. The checker requires
the expected reference files and newly produced sensitivity results; missing baselines or outputs
fail the default check. PDF and SVG files are generated but are not compared by this checker.

For a numerical check across platforms with different fonts, run:

```
python cle100_repro/check_reproduction.py --numerical-only
```

This still checks all delivered main and sensitivity tables, JSON, and text, and explicitly reports
that PNG equality was not tested. It does not certify identical figures. `--skip-sensitivity`
explicitly excludes the alternative-network outputs and `COMPARISON.md`; `aggregate.sh` passes
that flag only when `SKIP_SENS=1`. A check with this flag does not validate Supplementary Table 8.

Checker and public-distribution regression tests (no additional dependencies):

```
python -m unittest discover -s cle100_repro/tests -v
```

The public-distribution test requires that only the six example Parquet files remain in
this module. A full local analysis generates event-index files under `out/event_iasym/`;
these, like external full inputs and generated state tables, must stay out of a public release.

The supplied delivery notes identify `reference/figs/fig8.*` with manuscript Fig. 7, and report
that rounding city coordinates to 4 decimals changes `reference/figs/fig7.*` from manuscript
Fig. 6 only through sub-pixel anti-aliasing (0.01% of pixels, at most 2/255 in intensity).
The checker compares against these supplied reference files, not against manuscript files.

## Notes on interpretation

- Meshedness is measured on each city's road-network representation, whose resolution (`res_m`)
  differs between cities; its level is therefore not comparable across cities or with Singapore's
  street-graph values. Only within-city gradients are used inferentially.
- Provider and region are fully confounded; provider differences describe observation conditions
  (sampling intervals differ between providers; Supplementary Note 9), not regions.
- Event-level values in Fig. 7a are descriptive and not on the scale of the paper's Table 2.
