"""Independent small trajectories lock the current event-level transition contract."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s3_metrics import event_transitions
from s6_event_iasym import event_iasym


class EventIndexTests(unittest.TestCase):
    def test_dense_gap_birth_dissolution_self_and_peak_boundary(self):
        frames = pd.DataFrame({"day": ["2026-02-02"] * 3, "cles_id": [9] * 3,
                               "frame_idx": [10, 12, 13], "state_K3": [0, 1, 1]})
        events = pd.DataFrame({"day": ["2026-02-02"], "cles_id": [9], "peak_idx": [12]})
        src, dst, formation = event_transitions(frames, events, 3)[("2026-02-02", 9)]
        # Dense sequence S0, S1, S0, S2, S2, S0, including the gap and both endpoints.
        np.testing.assert_array_equal(src, [0, 1, 0, 2, 2])
        np.testing.assert_array_equal(dst, [1, 0, 2, 2, 0])
        np.testing.assert_array_equal(formation, [True, True, True, True, False])

    def test_single_shared_source_row_is_enough_for_event_index(self):
        # Source 1 has formation probabilities (.5,.5) over destinations 1,2;
        # recovery probabilities (1,0); the TV is .5, with only two/one counts.
        result = event_iasym(np.array([1, 1, 1]), np.array([1, 2, 1]),
                             np.array([True, True, False]), 2)
        self.assertEqual(result, (0.5, 1, 2, 1))

    def test_no_shared_source_state_has_no_defined_index(self):
        result = event_iasym(np.array([1, 2]), np.array([2, 0]),
                             np.array([True, False]), 2)
        self.assertTrue(np.isnan(result[0]))
        self.assertEqual(result[1:], (0, 1, 1))


class EventIndexAverageTests(unittest.TestCase):
    def test_rows_are_averaged_without_weights(self):
        # Row 1: formation (1,0), recovery (0,1) -> TV 1. Row 2: identical -> TV 0.
        src = np.array([1, 2, 1, 2, 2, 2])
        dst = np.array([1, 2, 2, 2, 2, 2])
        formation = np.array([True, True, False, False, False, False])
        self.assertEqual(event_iasym(src, dst, formation, 2)[:2], (0.5, 2))


if __name__ == "__main__":
    unittest.main()
