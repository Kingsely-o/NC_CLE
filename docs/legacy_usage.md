> Historical portable-library usage. For the current paper, start with the repository README and the frozen 103-day Singapore / 100-city entry points. The generic figures below retain historical working numbers.

# Congestion life-cycle events: morphological state analysis

Analysis code for the study of how urban congestion evolves in shape over
its life cycle, and how those pathways relate to the local road network the
congestion sits on.

A **congestion life-cycle event (CLE)** is one connected episode of
congestion followed from emergence to dissolution. At every frame of its
life the congested footprint is described by six graph-native morphological
descriptors; recurrent morphologies are learned from those descriptors as a
compact state alphabet, and each event's trajectory is read as a path over
that alphabet. Separately, and from the road graph alone, the fixed road
substrate under each event is characterised, both categorically (five
street-pattern templates plus a mixed class) and continuously (closedness,
the planar meshedness of the local road graph). The analyses then ask
whether events on different substrates travel different paths.

## Scope

This repository covers **everything downstream of event extraction**: state
learning and model-order selection, substrate characterisation, the
statistical models, the robustness and identification checks, and the
figures. Event extraction itself is not included, and no dataset ships
here. The analysis starts from two tables, documented in
[docs/input_schema.md](input_schema.md), and is agnostic to how they
were produced.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or newer.

## Configure

Every path is an environment variable; nothing is hardcoded.

```bash
export CLE_INPUT=/path/to/extracted          # frame_features.csv.gz
export CLE_STATE=/path/to/state_layer        # written by learn_states, read by all
export CLE_OUT=/path/to/results              # analysis results
export CLE_FIGURES=/path/to/figures          # rendered figures
```

Unset, they default to folders inside the repository (`data/input`,
`data/state_layer`, `outputs`, `figures_out`).

Two properties of the corpus itself are read the same way, from
`cle/config.py`:

```bash
export CLE_FRAME_MINUTES=5    # minutes between consecutive frames
export CLE_CELL_SIZE=2        # spatial cell side, in coordinate units (km)
```

Only durations reported in minutes depend on the first; everything else is
measured in frames.

## Run

Scripts are modules, so run them with `-m` from the repository root.

**1. Build the state layer.** The substrate classification first, then the
states, which carry the class labels onto every frame.

```bash
python -m analysis.classify_substrate
python -m analysis.learn_states --sweep                       # model order only
python -m analysis.learn_states --k 5 \
    --substrate-labels "$CLE_OUT/substrate/event_substrate_labels.csv"
```

`--sweep` runs the pre-registered model-order rule and stops. Passing
`--k` builds at a fixed resolution and records that the resolution was
chosen; without it the selected K is used. When no K reaches the stability
floor, the alphabet is a chosen resolution and must be reported as one.

The state layer is built at whatever K you choose, but several downstream
scripts and every figure assume the five-state alphabet the study adopted:
they name S1 to S5 explicitly. Building at another resolution therefore
needs those state lists widened; grep for `range(1, 6)` to find them.

**2. Run the analyses.** `dynamics_contrasts` writes the event-level table
the others read, so it goes first; the rest are independent.

```bash
python -m analysis.dynamics_contrasts          # the main contrasts
python -m analysis.dwell_asymmetry             # dwell times, I_asym, L_rec
python -m analysis.recovery_dynamics           # recovery and clearance outcomes

python -m analysis.occupancy_control           # is dominance an occupancy effect?
python -m analysis.occupancy_matching          # matched, under both denominators
python -m analysis.exposure_adjustment         # repertoire at equal exposure
python -m analysis.spatial_and_size            # spatial and size robustness
python -m analysis.exogenous_window            # outcome-independent windows
python -m analysis.dominance_on_discs          # contrast under relabelling
python -m analysis.structural_diagnostic_probe

python -m analysis.asymmetry_class_contrasts   # direct between-class contrasts
python -m analysis.glm_robustness              # bounded and count models
python -m analysis.regime_dominance_tests      # by demand regime
python -m analysis.clearance_models            # closedness and clearance time

python -m analysis.k_sweep                     # resolutions side by side
python -m analysis.model_order_battery         # model-order criteria
python -m analysis.algorithm_robustness        # other clustering algorithms
```

**3. Draw the figures.**

```bash
python -m figures.fig_state_dynamics
python -m figures.fig_structural_contrast
python -m figures.fig_regime_pathways
python -m figures.fig_composition_and_regimes
python -m figures.fig_state_separation
python -m figures.fig_identification
python -m figures.fig_occupancy
python -m figures.table_irreversibility
```

**4. Re-apply the framework to a further corpus.** Optional, and entirely
separate: given another corpus of already-extracted events, learn its
alphabet from scratch and measure the process quantities. Each corpus is
processed on its own, and nothing is pooled or compared across corpora.

```bash
python -m replication.select_k  --corpus NAME    # the whole sweep
python -m replication.select_k  --corpus NAME --k 5   # or one K at a time
python -m replication.fit_states --corpus NAME
python -m replication.pathway_diagram --corpus NAME \
    --classes substrate.csv --class-label CLASS --ground-sampling-m 6.0
```

`pathway_diagram` draws the corpus's state pathway in the same cell
convention as the main-analysis regime-pathway figure, optionally
restricted to one substrate class, and reports the growth-walk terminus
under both the absolute and the dwell-invariant stopping rule; a terminus
that moves between the two is stopping-rule-sensitive and must not be
read as a substrate property.

`run_all.sh` runs steps 1 to 3.

## Layout

```
cle/                the library
  descriptors.py    the six morphological descriptors of a footprint
  states.py         normalisation, model-order selection, clustering, naming
  substrate.py      template scoring and the within-corpus calibration
  phases.py         life-cycle phase from the occupancy curve
  transitions.py    transition matrices and the asymmetry index
  paths.py          locations, from environment variables

analysis/           one script per analysis, each writing a JSON result
figures/            one script per figure
replication/        the same framework on a further, independent corpus
docs/               the input schema
```

## Conventions worth knowing before reading the code

- **Dominance** is the share of an event's active frames in which one
  connected component holds at least 80% of the congested length. It is
  computed from raw frame geometry, never from the learned states, so it
  does not depend on the resolution K.
- **Active frames** are those with a congested footprint. The state
  layer assigns the uncongested state S0 to frames below the shape gate;
  the event-level outcomes select active frames as those with occupancy
  above zero, which is the same set.
- **Repertoire** is the count of distinct states an event visits. It grows
  with the number of frames observed, so `exposure_adjustment` refits every
  repertoire contrast with an exposure term.
- **Transitions** come in two conventions, which must not be mixed. The
  figures and tables that report a transition statistic count strictly
  adjacent frame pairs of the full sequence, uncongested frames included.
  The pooled `transition_probabilities.csv` written by `learn_states`
  instead counts consecutive recorded frames, which may bridge a gap, and
  is used where a recorded-observation count is wanted.
- **Inference** clusters standard errors on 2 km spatial cells by default,
  with day-clustered and heteroskedasticity-robust variants alongside.
  Permutation and shuffle comparisons are one-sided against the upper tail
  with `p = (1 + #{null ≥ observed}) / (1 + B)`, so the smallest attainable
  value is `1 / (B + 1)`.
- **The asymmetry index** has a positive floor that falls as more
  transitions are observed. Values are never compared across groups without
  a matched null; see `asymmetry_class_contrasts.py`.

## Reproducibility

Random seeds are fixed in the scripts. Clustering uses mini-batch k-means
with 30 initialisations for the adopted fit, so a rerun reproduces the
published partition; bootstrap and permutation counts are module-level
constants. Results are written as JSON next to the tables they were
computed from, one file per analysis, so every number in the paper can be
traced to the script and the artefact that produced it.

## License

MIT. See [LICENSE](../LICENSE).
