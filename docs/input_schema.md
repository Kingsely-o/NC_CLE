# Input schema

The analysis begins after event extraction. It needs two tables, plus a
road graph only if you want to recompute the morphological descriptors
yourself rather than supply them.

A congestion life-cycle event (CLE) is a connected episode of congestion
followed from emergence to dissolution, observed at a regular sampling
cadence. Everything below is per event or per frame of an event; nothing
about how the events were extracted, or where the underlying measurements
came from, is used by any script in this repository.

---

## 1. Per-frame descriptors — `frame_features.csv.gz`

One row per recorded frame of every event, ordered arbitrarily. Read by
`analysis/learn_states.py` and `analysis/k_sweep.py`.

| column | type | meaning |
| --- | --- | --- |
| `event_id` | str | event identifier, unique across the corpus |
| `day` | str | day the event belongs to, any stable label |
| `frame_index` | int | frame counter within the day; consecutive integers are one sampling step apart |
| `ts` | str | timestamp of the frame (optional, carried through) |
| `is_anchor_zero` | bool | true for the padded uncongested frames at the event's edges |
| `n_active_links` | int | congested segments at this frame; frames below 4 take the uncongested state |
| `peak_cov_km` | float | the event's peak congested extent, repeated on every frame |
| `duration_min` | float | the event's duration, repeated on every frame |
| `size` | float | log(1 + congested length in km) |
| `frag` | float | log(1 + (components − 1)) under shared-node adjacency |
| `solidity` | float | convex-hull area of the segment midpoints over their principal-axis bounding box |
| `elong` | float | log(sqrt(λ₁ / λ₂)) of the length-weighted midpoint covariance |
| `branchy` | float | congested-subgraph nodes of degree ≥ 3 per km |
| `loops` | float | log(1 + cyclomatic number) |
| `A` | float | occupancy: congested length over the substrate's road length |
| `Rmax` | float | share of congested length in the largest component |
| `severity` | float | length-weighted mean speed shortfall, in [0, 1] |

The six descriptors are the clustering space. `A`, `Rmax` and `severity`
are carried but never clustered on, so the state alphabet is a statement
about shape alone and the dominance results do not depend on the
resolution K.

`cle/descriptors.py` is a reference implementation: given a congested
segment set and the road graph it sits on, it returns exactly these
columns.

## 2. Per-event substrate signatures — `event_substrate_signatures.csv`

One row per event, describing the fixed road network the event sits on,
measured from the road graph alone and never from the congestion. Read by
`analysis/classify_substrate.py` and by every event-level model.

| column | type | meaning |
| --- | --- | --- |
| `event_id` | str | joins to the frame table |
| `day` | str | as above |
| `alpha`, `alpha_raw` | float | closedness: planar meshedness of the substrate's road graph, in [0, 1] |
| `junc_per_km` | float | junction density of the substrate |
| `sig_elong` | float | elongation of the substrate |
| `sig_H_theta` | float | entropy of the substrate's street-bearing distribution |
| `sig_single_dir` | float | concentration in a single bearing |
| `sig_ortho` | float | orthogonality of the bearing distribution |
| `sig_radiality` | float | radial organisation about the window centre |
| `sig_mesh` | float | meshedness on the signature scale |
| `sig_branch` | float | branchiness on the signature scale (recalibrated from `junc_per_km`) |
| `substrate_length_km` | float | road length inside the window |
| `centroid_x`, `centroid_y` | float | projected coordinates of the event, in metres; used for spatial clustering and block bootstraps |
| `peak_ts` | str | timestamp of the event's peak, for the time-of-day covariates |
| `peak_cov_km` | float | peak congested extent |
| `duration_min` | float | event duration |

Two window conventions appear. The main analysis reads the substrate in a
buffer drawn around the event's footprint. The identification checks read
it inside fixed-radius discs anchored at the event's first active frame,
a window that cannot inherit the event's extent or shape; those tables
carry the same columns and live in `<CLE_OUT>/onset_windows/`.

## 3. A further corpus — `<corpus>/frames.parquet`

Only for `replication/`, which re-applies the framework to another
independently processed corpus. One row per frame of every event, and
nothing else: the corpus is handled entirely on its own.

| column | type | meaning |
| --- | --- | --- |
| `day` | str | day the event belongs to |
| `cles_id` | str/int | event identifier within the day; `day` and `cles_id` together identify an event |
| `frame_idx` | int | frame counter within the day; consecutive integers are one sampling step apart |
| `ffp` | int | frames from the event's peak, negative before it; the phase of a frame follows from its sign |
| `size`, `frag`, `solidity`, `elong`, `branchy`, `loops` | float | the six descriptors, **already on a common [0, 1] scale fit within this corpus alone** (`cle.states.robust_bounds` and `cle.states.normalise` produce exactly this) |
| `stratum` | str | optional demand-regime label, carried through untouched |

The loader rejects a table whose descriptors fall outside [0, 1], because
a corpus normalised against anything but itself would break the
independence the check depends on. Rows are sorted on load, since the
transition and dwell machinery reads consecutive rows.

The sampling cadence in minutes is a constant in
`replication/config.py`; set it to the corpus's own cadence before the
first run.

## 4. Road graph (optional)

Needed only by `cle/descriptors.py`, if you compute the descriptors
yourself. A dict of arrays over segments:

| key | meaning |
| --- | --- |
| `length_km` | per-segment length |
| `start_node`, `end_node` | per-segment endpoint node ids |
| `node_to_links` | node id → the segments incident on it |

with projected midpoint coordinates `x` and `y` passed alongside.

---

## Derived tables

`analysis/learn_states.py` writes the state layer into `CLE_STATE`, and
everything downstream reads that folder:

| file | contents |
| --- | --- |
| `frame_state_table.csv.gz` | the frame table above, plus `state`, `state_index`, `cluster`, the normalised descriptors, `phase`, `relative_t` and the substrate class |
| `state_catalog.csv` | one row per state: median descriptor profile, support, name, morphological family |
| `k_selection.csv` | the model-order sweep: split-half agreement and smallest-cluster support at each K |
| `transition_probabilities.csv` | long-format transition counts and probabilities, by group and phase |
| `state_layer_summary.json` | resolution, selection reason, normalisation bounds, state names |
