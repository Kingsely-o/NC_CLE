# Data included in this repository

This repository distributes analysis code, small example datasets, selected aggregate results and reference artwork. **Full study datasets are not included.** It does not distribute raw road-speed observations or provider screenshots.

| Material | Distribution |
|---|---|
| Singapore examples | Ten complete events, two per network class; 80 frames. |
| External-city examples | Ten complete events in each of Chicago and Paris; 120 frames in total. |
| Other existing illustration inputs | Five Singapore event sequences, 203 frames, for inspecting figure assembly. |
| Aggregate evidence | City/class/state summaries, model-order summaries, numerical reference statistics and input hashes. |
| Full event/frame tables | External inputs only, including event-level tables formerly stored with plotting references. |
| Raw traffic observations/screenshots | Not included. |

Examples are subsets selected to illustrate the input format. They are not representative samples for inference and must not be used to reproduce full-study estimates. The full-analysis entry points reject missing or mismatched full inputs instead of silently using examples. Reference artwork is a comparison asset, not evidence that its full underlying data are bundled.

External input locations are documented in the module READMEs:

- `SINGAPORE_DATA_ROOT`: Singapore processed data with `state/` and `onset_windows/`.
- `CLE100_DATA_ROOT`: complete external-city processed data.
- `PAPER_VISUALS_SIGNATURES`: full Singapore event signatures for Fig.1.
- `PAPER_FIG7_EVENTS`: historical November 1 Fig.7 input, used only by the
  archived renderer under `paper_external_figures/legacy_20261101/`.

The strict Singapore checker additionally needs its full event-level reference supplied outside the repository. No commitment to distribute that private material is made here.

The November 14 ZIP's complete external-city tables are used as local
validation inputs through `CLE100_DATA_ROOT`; they are not added to Git.
The November 13 manuscript's data-availability statement describes a broader
derived-data release than this repository supplies. Authors need to reconcile
that statement with their intended release policy; this update does not change
the manuscript or publish those full tables.

Before committing release changes, run `python scripts/check_data_scope.py`. It checks tracked table locations and row budgets as a regression guard; it complements manual content review rather than establishing a general privacy guarantee.

Suggested code/data availability wording, subject to the authors' final policy:

> Analysis code and small example datasets are available in the associated GitHub repository. Full study datasets are not included in this repository.

The software license does not grant rights to unprovided source observations. Natural Earth retains its public-domain attribution.
