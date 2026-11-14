# 100-city analysis: current manuscript code and small examples

中文简述：本模块按 2026 年 11 月 13 日正式稿更新，复现正文四面板 Fig.6、
补充说明 8 及补充表 6 的百城清单。公开代码保留芝加哥、巴黎各 10 个完整事件
作为表结构示例；完整逐事件、逐帧输入不随仓库发布。完整运行需用
`CLE100_DATA_ROOT` 指定与输入哈希清单匹配的外部数据目录。

The analysis concerns 100 external cities, 2–8 February 2026. Each city's congestion states
are learned independently. Singapore is a separate reference and enters no external-city
statistic. The workflow begins with processed event/frame descriptions and measured local
road networks; it does not reconstruct events from original provider observations.

| Current manuscript item | Entry point | Output |
|---|---|---|
| Fig.6a–c: coverage, local meshedness, K diagnostics and class shares | `s2_states.py`, `s3_metrics.py`, `s4_aggregate.py`, `fig6.py` | `out/cities_summary.csv`, `out/summary.json`, `figs/fig6.pdf/.png/.svg` |
| Fig.6d: six class distributions of the event-level phase index | `s6_event_iasym.py`, `fig6.py` | `out/fig6d_class_summary.csv` and Fig.6d |
| Supplementary Note 8 / Table 6: complete city inventory | `s4_aggregate.py` | `out/cities_summary.csv` |

The current paper has no Fig.7 or Supplementary Tables 7–8. The earlier scatter, regression,
and cross-K class-comparison panels are excluded from the default manuscript workflow.

## Install and inspect the examples

```bash
python -m pip install -r cle100_repro/requirements.txt
python cle100_repro/demo.py
```

The demo reads only the two bundled examples (20 events, 120 active frames), reports their
schemas and six descriptors, and previews the ordered state-model inputs. It does not fit
city states or estimate any paper result. Full-study inputs have their own checks and are
never replaced with examples automatically.

## Full run with externally supplied data

From the repository root:

```bash
export CLE100_DATA_ROOT=/absolute/path/to/full/cle100-data
PY=python NJOBS=4 bash cle100_repro/run_all.sh
python cle100_repro/check_reproduction.py
```

The external directory must contain `cities100.csv` and 100 city files in each of `frames/`,
`substrate/`, and `substrate_skel/`. Entry points verify all 301 SHA-256 hashes in
`data/full_input_manifest.json` before scheduling. The new manifest matches the processed
inputs delivered in `cle100_repro_20261114.zip`. The basemap remains at the bundled
`data/ne_110m_countries.geojson`, independently of the external input root.

The run fits states, calculates city descriptions and event-level indices, aggregates the
coverage data, draws Fig.6, and performs strict comparison with the frozen references.
`work/states/` stores generated labels and model-order records; the external input directory
is not modified. Other generated products are in `out/`, `out_skel/`, `figs/`, and `logs/`.
These directories are ignored by Git and are not part of the public data distribution.

`NJOBS` controls parallel cities, and `PY` selects the interpreter. Bash and xargs are required
(Linux, macOS or WSL). For PBS, adapt `pbs/percity_array.pbs`, submit from the module directory,
then run `bash aggregate.sh` after every city has finished. `percity.sh CITY` checks the city's
four required input files before processing. Both `run_all.sh` and `aggregate.sh` clear
inherited variant/city-set variables so that the main run cannot silently become an 80-city
or skeleton-only run.

Alternative-network descriptions and 100/90/80-city summaries remain available as additional
sensitivity diagnostics; they are not numbered tables in the current paper. They run by
default. To omit them explicitly, use `SKIP_SENS=1`; the runner then invokes the checker with
`--skip-sensitivity` and reports the reduced scope.

## Input tables and measurement conventions

| File | Contents |
|---|---|
| `cities100.csv` | City identifier/name, provider, coordinates (four decimals), spatial resolution in metres |
| `frames/CITY.parquet` | One row per retained active event frame: event/day keys, frame index/minute, area, component count, solidity, elongation, branchiness, holes, largest-component share, active-frame count |
| `substrate/CITY.parquet` | One row per event: template, meshedness `alpha`, opaque 2 km site code |
| `substrate_skel/CITY.parquet` | Same measurements on the alternative network representation |

The full processed inputs contain 100,737 retained events and 2,192,454 active frames.
Retained events have at least six active frames. Local class uses the 1 km onset-centred disc;
local meshedness uses the 2 km disc. Meshedness is missing when fewer than three junctions
are present. Class mapping and all fixed thresholds/seeds are in `config.py`.

State learning uses the six morphology descriptors, each normalised within city by the
active-frame 5th–95th percentiles. It evaluates K=3–8 with MiniBatchKMeans (five initialisations,
batch size 2048), five random half splits, median split-half ARI, and minimum cluster share.
It selects the largest K with ARI≥0.75 and minimum share≥0.005; otherwise it uses maximum ARI
and flags the fallback. Cities with fewer than 2,000 eligible active frames have no state model.
The reference contains 97 models and 16 fallbacks. K is an operational resolution, not evidence
for uniquely separated physical states.

Fig.6d uses the city's selected K and one index per classified event. The event's dense frame
index includes intermediate S0 gaps, a formation birth transition and recovery dissolution
transition; self-transitions are retained. A source row enters when it occurs at least once
in each phase. This differs from Singapore's class-level row-support threshold and transition
accounting. Missing meshedness does not exclude an otherwise defined event index.

The reference distribution contains 98,011 classified events from 97 cities, after excluding
2,716 classified events without a defined index; ten unclassified events do not enter class
summaries. `fig6d_class_summary.csv` records counts, mean, standard deviation, quartiles and
the share at one for every class and the combined population. The violin width is normalised
within class; the grey bar is the event IQR, the white mark its median, and the black point
its mean. Sparse event counts can produce nonzero indices under identical phase rules.
Absolute event indices are descriptive and are not on the scale of Main Table 2.

Cities in Fig.6b,c are ordered by median meshedness, then upper quartile, descending zero
fraction and city identifier. Cross-city meshedness levels differ with road-network resolution
and are not directly comparable with Singapore's street-graph values. Class shares describe
observed events, not citywide road shares. `class_share_pooled` in machine-readable summaries
pools events; it must not be substituted for the city-equal group averages in Note 8.

## Strict reproduction check

The default checker requires Fig.6 PNG, all current descriptive tables/JSON, and both network
representations including `COMPARISON.md`. Missing outputs or baselines fail. Numerical
comparison uses rtol=1e-6 and atol=1e-9. PNGs are compared pixel by pixel; PDF/SVG bytes are
not compared. `--numerical-only` explicitly omits PNG equality. `--skip-sensitivity` explicitly
omits alternative-network comparisons. Neither flag certifies the omitted scope.

Current references and their source/projection are documented in [reference/README.md](reference/README.md).
The original supplied references remain frozen; no successful run is inferred from merely
importing them. See [VALIDATION.md](VALIDATION.md) for historical results and this update's
verification scope. Arial/Helvetica/Nimbus Sans/Liberation Sans availability can change PNGs
without changing the underlying numbers; the supplied reference used Nimbus Sans.

## Optional historical diagnostics

```bash
K_SENSITIVITY=1 PY=python NJOBS=4 bash cle100_repro/run_all.sh
EXTRA_DIAGNOSTICS=1 PY=python NJOBS=4 bash cle100_repro/run_all.sh
```

`K_SENSITIVITY=1` computes the earlier per-K class models, emits
`out/K_SENSITIVITY_FACTS.md` / `k_sensitivity_facts.json` and
`figs/figS_k_sensitivity.pdf/.png`, and adds their comparison to the checker with
`--with-k-sensitivity`. This is an additional unnumbered figure, not a current manuscript
panel. The optional regression models can retain numerical optimiser drift across platforms.

`EXTRA_DIAGNOSTICS=1` additionally runs `s6b_tercile_matrix.py`, `s6_aggregate.py` and
`s6e_figure_facts.py`, producing older meshedness/index regression and binning reports.
They are historical exploratory diagnostics, are not current-paper claims, and are outside
the default current-paper acceptance check. Their supplied frozen outputs are isolated under
`reference/diagnostics/`; their presence cannot make the current check pass.
