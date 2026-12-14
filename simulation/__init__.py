"""Synthetic Singapore corpus for running and checking the analysis.

`calibrate` writes the aggregate statistics of the study corpus to
parameters.json; `generate` draws input tables with the study's layout from
them; `state_layer` labels the frames with the adopted five-state model; `run`
runs the Singapore analysis modules on the result and compares the reported
quantities (`summary`) with docs/expected_output/simulation_demo.json.
"""
