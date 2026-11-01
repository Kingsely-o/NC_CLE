# Two-city input example

These genuine derived samples contain Chicago and Paris, ten complete congestion events
per city. Each event has six active frames: 20 events and 120 frames in total. Each city has
three matching Parquet tables (`frames`, `substrate`, `substrate_skel`), alongside city metadata.
The six Parquet files total 33,800 bytes.

Selection was deterministic: among complete events with matching main and alternative
network records, choose the ten shortest per city, breaking ties by day and event ID.
`manifest.json` records the selection and counts. This convenience sample is not intended
to represent either city's distribution.

From the repository root, after installing the fixed requirements, run:

```bash
python cle100_repro/demo.py
```

The demo prints the table schemas, the six descriptors (`size`, `frag`, `solidity`, `elong`,
`branchy`, `loops`) using the existing descriptor function, and a frame-ordered preview of
state-model inputs. It does not perform city normalization, learn state labels, estimate
paper endpoints, or reproduce the 100-city results. No scientific thresholds or settings
are changed for the demo. The full-analysis entry point refuses this subset.
