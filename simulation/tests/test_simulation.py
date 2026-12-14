"""The simulator honours the input schema and the method recovers its answer."""

import json
from pathlib import Path
import unittest

import numpy as np

from cle.descriptors import DESCRIPTORS, MIN_SEGMENTS
from simulation import demo
from simulation.generate import SimulationConfig, simulate

EXPECTED = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "expected_output"
    / "simulation_demo.json"
)
SMALL = SimulationConfig(events_per_class=10)


class GeneratorTests(unittest.TestCase):
    def test_schema_and_activity_rule(self):
        frames = simulate(SMALL)
        required = {
            "event_id",
            "day",
            "frame_index",
            "n_active_links",
            "A",
            "Rmax",
            "severity",
            "dominant_substrate_type",
            *DESCRIPTORS,
        }
        self.assertTrue(required <= set(frames.columns))
        active = frames["n_active_links"] >= MIN_SEGMENTS
        self.assertTrue((active == (frames["planted_state"] >= 0)).all())
        self.assertTrue((frames.loc[~active, DESCRIPTORS] == 0).all().all())
        self.assertTrue((frames[DESCRIPTORS] >= 0).all().all())
        self.assertTrue(frames["solidity"].between(0, 1).all())

    def test_frames_are_consecutive_within_events(self):
        frames = simulate(SMALL)
        steps = frames.groupby("event_id")["frame_index"].diff().dropna()
        self.assertTrue((steps == 1).all())

    def test_same_seed_same_corpus(self):
        self.assertTrue(simulate(SMALL).equals(simulate(SMALL)))
        other = simulate(SimulationConfig(events_per_class=10, seed=1))
        self.assertFalse(
            np.allclose(simulate(SMALL)["size"].head(50), other["size"].head(50))
        )

    def test_rejects_inconsistent_lengths(self):
        with self.assertRaises(ValueError):
            simulate(SimulationConfig(min_active_frames=30, max_active_frames=20))


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result, _ = demo.run()

    def test_all_recovery_checks_pass(self):
        failed = [k for k, v in self.result["checks"].items() if not v]
        self.assertEqual(failed, [])

    def test_adopted_resolution_is_the_planted_one(self):
        order = self.result["model_order"]
        self.assertEqual(order["adopted_K"], demo.PLANTED_K)
        self.assertEqual(
            [row["K"] for row in order["sweep"]],
            list(range(demo.K_MIN, demo.K_MAX + 1)),
        )

    def test_stdout_payload_matches_expected_structure(self):
        expected = json.loads(EXPECTED.read_text())
        self.assertEqual(set(self.result), set(expected))
        self.assertEqual(self.result["simulation"], expected["simulation"])
        self.assertEqual(self.result["checks"], expected["checks"])


if __name__ == "__main__":
    unittest.main()
