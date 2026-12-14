"""Regression tests for the Table 2 measurement conventions."""

import unittest

import numpy as np
import pandas as pd

from figures import table_irreversibility as table


def transition_events(klass, source, growth_to, recovery_to, count=50,
                      prefix="event"):
    """Independent two-frame events make the expected transition counts exact."""
    rows = []
    for phase, destination in (("growth", growth_to),
                               ("recovery", recovery_to)):
        for i in range(count):
            event = f"{prefix}-{phase}-{i}"
            for frame, state in enumerate((source, destination)):
                rows.append({"event_id": event, "day": "2025-01-06",
                             "frame_index": frame, "state": state,
                             "phase": phase, "A": float(state != "S0"),
                             "peak_cov_km": 1.0,
                             "dominant_substrate_type": klass})
    return rows


class Table2Tests(unittest.TestCase):
    def test_insufficient_support_is_unavailable(self):
        frames = pd.DataFrame(transition_events(
            "linear_corridor", "S0", "S1", "S2", count=49))
        report = table.build_report(frames, classes=["linear_corridor"],
                                    bootstrap_draws=8, permutation_draws=16)
        row = report["assembly"]["linear_corridor"]
        self.assertEqual(row["supported_rows"], [])
        self.assertEqual(row["n_supported_rows"], 0)
        self.assertIsNone(row["I_All"])
        self.assertEqual(row["I_CI95"], [None, None])
        self.assertEqual(report["common_rows"], [])
        self.assertIsNone(row["I_common_minus_null"])
        self.assertEqual(row["n_null_draws"], 0)

    def test_steps_do_not_bridge_gaps_or_events(self):
        frames = pd.DataFrame({
            "event_id": ["a", "a", "a", "b"],
            "frame_index": [0, 2, 3, 4],
            "state": ["S0", "S1", "S2", "S3"],
            "phase": ["growth", "recovery", "growth", "growth"],
            "day": ["2025-01-06"] * 4,
            "dominant_substrate_type": ["linear_corridor"] * 4})
        steps = table.strict_steps(frames)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps.iloc[0]["si"], 1)
        self.assertEqual(steps.iloc[0]["di"], 2)
        self.assertFalse(steps.iloc[0]["is_growth"])

    def test_common_rows_are_full_data_intersection(self):
        rows = transition_events("linear_corridor", "S0", "S1", "S1")
        rows += transition_events("linear_corridor", "S1", "S2", "S3",
                                  prefix="extra")
        rows += transition_events("grid_like", "S0", "S1", "S1",
                                  prefix="grid")
        report = table.build_report(pd.DataFrame(rows),
                                    classes=["linear_corridor", "grid_like"],
                                    bootstrap_draws=8, permutation_draws=16)
        corridor = report["assembly"]["linear_corridor"]
        self.assertEqual(report["common_rows"], ["S0"])
        self.assertEqual(corridor["supported_rows"], ["S0", "S1"])
        self.assertAlmostEqual(corridor["I_All"], 0.5)
        self.assertAlmostEqual(corridor["I_common_rows"], 0.0)
        self.assertEqual(corridor["n_transitions"], 200)

    def test_null_adjustment_preserves_original_rng_consumption(self):
        frames = pd.DataFrame(transition_events(
            "linear_corridor", "S0", "S1", "S2"))
        frames["day"] = np.where((np.arange(len(frames)) // 2) % 2 == 0,
                                  "2025-01-06", "2025-01-07")
        report = table.build_report(frames, classes=["linear_corridor"],
                                    bootstrap_draws=8, permutation_draws=16)
        row = report["assembly"]["linear_corridor"]
        steps = table.strict_steps(frames)
        growth = steps["is_growth"].to_numpy()
        destination = steps["di"].to_numpy()
        rng = np.random.default_rng(42)
        for _ in range(8):
            rng.choice(np.array(["2025-01-06", "2025-01-07"]), 2,
                       replace=True)
        null = []
        for _ in range(16):
            shuffled = rng.permutation(growth)
            # Only two destinations: TV is the difference in their S1 shares.
            null.append(abs((destination[shuffled] == 1).mean()
                            - (destination[~shuffled] == 1).mean()))
        self.assertAlmostEqual(row["I_common_rows"], 1.0)
        self.assertAlmostEqual(row["null_mean"], np.mean(null))
        self.assertAlmostEqual(row["I_common_minus_null"], 1 - np.mean(null))
        self.assertEqual(row["n_null_draws"], 16)
        self.assertNotIn("p_permutation_common_rows", row)
        self.assertNotIn("p_permutation_common_rows", report["table_rows"][0])

    def test_manuscript_baseline_uses_historical_four_digit_source(self):
        # Organic's published +0.068 came through the archived 0.0675 JSON.
        self.assertEqual(table.manuscript_adjustment(0.067494237), "+0.068")
        self.assertIsNone(table.manuscript_adjustment(None))


if __name__ == "__main__":
    unittest.main()
