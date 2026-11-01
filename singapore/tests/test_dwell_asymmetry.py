"""Transition conventions used by the current pooled Singapore result."""
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from analysis import dwell_asymmetry


class PhaseMatricesTest(unittest.TestCase):
    def test_pooled_result_requires_fifty_transitions_in_both_phases(self):
        records = []
        for source, count in (("S0", 50), ("S1", 50), ("S2", 49)):
            for phase in ("growth", "recovery"):
                for i in range(count):
                    event = f"{source}-{phase}-{i}"
                    records.extend([
                        {"event_id": event, "frame_index": 0, "state": source,
                         "phase": phase, "A": int(source != "S0")},
                        {"event_id": event, "frame_index": 1, "state": "S0",
                         "phase": phase, "A": 0},
                    ])
        with TemporaryDirectory() as folder:
            with patch.object(dwell_asymmetry, "resolution", return_value=["S0", "S1", "S2"]), \
                 patch.object(dwell_asymmetry.pd, "read_csv", return_value=pd.DataFrame(records)), \
                 patch.object(dwell_asymmetry, "OUT", Path(folder)):
                dwell_asymmetry.main()
            result = json.loads((Path(folder) / "dwell_asymmetry.json").read_text())
        self.assertEqual(result["supported_rows"], ["S0", "S1"])

    def test_gaps_and_event_boundaries_are_not_transitions(self):
        frames = pd.DataFrame({
            "event_id": ["a", "a", "a", "b", "b"],
            "frame_index": [0, 1, 3, 4, 5],
            "state": ["S0", "S1", "S0", "S1", "S0"],
            "phase": ["growth", "recovery", "recovery", "recovery", "onset"],
        })
        g, r, gc, rc = dwell_asymmetry.phase_matrices(frames, ["S0", "S1"])
        np.testing.assert_array_equal(gc, [[0, 1], [0, 0]])
        np.testing.assert_array_equal(rc, [[0, 0], [1, 0]])
        np.testing.assert_array_equal(g, gc)
        np.testing.assert_array_equal(r, rc)

    def test_source_phase_and_self_transitions_are_retained(self):
        frames = pd.DataFrame({
            "event_id": ["a"] * 4, "frame_index": [3, 1, 0, 2],
            "state": ["S0", "S1", "S0", "S1"],
            "phase": ["residual", "peak_plateau", "onset", "recovery"],
        })
        _, _, gc, rc = dwell_asymmetry.phase_matrices(frames, ["S0", "S1"])
        np.testing.assert_array_equal(gc, [[0, 1], [0, 1]])
        np.testing.assert_array_equal(rc, [[0, 0], [1, 0]])


if __name__ == "__main__":
    unittest.main()
