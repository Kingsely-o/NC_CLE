# Current manuscript Figures 6 and 7

These two plotting packages redraw the **current manuscript artwork from frozen,
derived plotting inputs**, with complete event records supplied externally.
They preserve the corresponding manuscript source
layouts, colours, quantities, and confidence-interval classifications. They are
separate from the ZIP scientific pipeline: recomputing that pipeline produces
new results and does not promise these frozen inputs or this artwork. The ZIP
scientific code and its reference outputs are not replaced by these packages.

## Run

Install `current_artwork_requirements.txt` in the chosen Python environment.
Run `render_current_artwork.py --figure all` with that Python, using the full
path to the script when outside this directory. `--figure 6` runs with the
published aggregate inputs. Before `--figure 7` or `--figure all`, set
`PAPER_FIG7_EVENTS` to the external complete event CSV. These modes fail clearly
without that input. No command needs to change the caller's working directory.
Each plot runs in its own process so that the original, different Matplotlib
style settings do not leak between figures. Imports use separate Python
packages and do not insert the caller's directory into the module search path.

| Current manuscript figure | Historical source retained here | Generated files |
| --- | --- | --- |
| Fig. 6 | `current_fig6/fig7.py` | `current_fig6/output/fig6_city_coverage.pdf`, `.png`, `.svg`, and `_preview.png` |
| Fig. 7 | `current_fig7/fig8.py` | `current_fig7/output/fig7_city_comparisons.pdf` and `.png` |

The historical source filenames predate manuscript renumbering. The wrapper
provides the supported entry point; the renderers can also run as package
modules from this directory. Generated output directories and Python caches
are ignored by Git; the small input data directories are explicitly included.

## Input boundary and meaning

The five bundled data files total **942,849 bytes**. Fig. 6 needs the city
summary, a coarse Natural Earth world outline, and a frozen Singapore summary.
Fig. 7 includes only its 100-row city summary and the 372-row per-city results
for K = 3–8. Its complete 76,894-row event table is **not distributed** and is
not replaced by a renamed sample. The two city summaries agree exactly on
their shared columns. No complete event-level data, raw traffic screenshots,
road-level observations, detailed GIS, or raw Singapore speed records are
bundled here.

The frozen city summaries contain 100 cities with 100,737 events. The class
counts total 100,727, leaving ten events outside those class counts; the
original plotting code keeps its original denominators. Ninety-seven cities
have a local state model, and 62 qualify for the Corridor–Gridded comparison.
The separate Singapore reference contains 8,947 events and 8,941 classified
events after excluding six tributary events.

The external full Fig. 7a input contains 76,894 event triples and 31,509 distinct rounded plotting
positions. Repeated positions are drawn once, but the means and permutation
baseline use **every event**. The zero-alpha bin contains 18,757 events;
positive alpha uses 19 quantile bins. This pooled, descriptive panel does not
estimate a within-city causal effect. Its displayed mean intervals retain the
source calculation treating events as independent; this publication wrapper
does not add a city-clustered uncertainty calculation. Fig. 7b uses the saved
intervals to classify 62 × 6 city/K comparisons, retaining insufficient-support
cells and the original selected-K block outlines. The external file must have
columns `alpha,I,base` and all 76,894 rows; a reduced sample is rejected by the
renderer. The verifier additionally checks the exact frozen-input SHA256.

```bash
PAPER_FIG7_EVENTS="$FULL_FIG7_EVENTS" \
  python paper_external_figures/render_current_artwork.py --figure 7
```

The repository does not contain a default full-event file or a private-machine
path. Obtain or create the complete input through the upstream analysis before
running this entry point. The old in-repository event filename is ignored by
Git to prevent accidental reintroduction.

These are drawing inputs, not a replacement for the full upstream analysis.
They cannot regenerate raw observations or refit models and clustering. The
unused legacy world-loader function in the Fig. 7 style module is retained as
source; Fig. 7 does not call it and needs no second world-outline file.
Its legacy `singapore_ref.py` is also retained but is not imported by Fig. 7.

## Fonts and verification

The figures were freshly rendered using an external private full-event input
where required, from a working directory outside the
repository with Python 3.10, NumPy 2.2.6, pandas 2.3.3, and Matplotlib 3.10.8.
Fig. 6 requires Arial and fails clearly if it is missing. The new Fig. 6 PNG
is byte-for-byte identical to the original native PNG. The original vector
PDF also matches the current manuscript's frozen Fig. 6 vector PDF.

Fig. 7 retains the source's font preference list. The frozen PDF uses Nimbus
Sans, whereas this Mac selects Arial, so this run preserves data and drawing
logic but has a small font-dependent bounding-box difference: **4,402 × 2,156**
pixels versus the original native **4,400 × 2,159**. The new Fig. 7 PNG is
therefore **not pixel-identical** to the frozen artwork. The original source
reference PDF itself matches the current manuscript's frozen Fig. 7 vector
PDF. Both new plots were visually inspected. Exact frozen artwork should be
taken from the manuscript references, not relabelled as newly regenerated.

`verify_current_artwork.py` checks public release hashes, original-function AST
hashes, city counts, shared summaries, confidence-interval cell counts, and
Singapore class totals. Without `PAPER_FIG7_EVENTS`, it reports **partial** with
the full-event check marked **required**. It checks event statistics and the
external file hash only when that input is supplied; it never treats an absent
full-event file as fully verified. It does not redraw figures. The provenance and verification JSON files record
the original and published hashes, adaptations, numerical checks, and the
font-related limitation.

Source identifiers in `CURRENT_ARTWORK_PROVENANCE.json` are relative to the
original manuscript collection and identify provenance rather than runtime
dependencies. In the Singapore JSON, only six absolute provenance path strings
were converted to relative `sg_cle_full103/...` source identifiers. All
numerical values and their upstream source hashes were preserved.
