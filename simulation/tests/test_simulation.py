"""The synthetic corpus follows the Singapore input schema and conventions."""

import csv
import gzip
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cle.descriptors import DESCRIPTORS, MIN_SEGMENTS
from simulation.generate import (
    SimulationConfig,
    load_parameters,
    simulate,
    simulate_frames,
)
from simulation.state_layer import label_frames
from simulation.summary import compare

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "singapore" / "examples"
EXPECTED = ROOT / "docs" / "expected_output" / "simulation_demo.json"
CATALOG = ROOT / "singapore" / "data" / "state" / "state_catalog.csv"
SMALL = SimulationConfig(scale=0.05, seed=1)
PARAMETERS = load_parameters()


def header(path: Path) -> list[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return next(csv.reader(stream))


class ParameterTests(unittest.TestCase):
    def test_parameters_hold_aggregates_only(self):
        """No array is long enough to carry one value per event or frame."""

        def longest(value) -> int:
            if isinstance(value, dict):
                return max([longest(v) for v in value.values()] or [0])
            if isinstance(value, list):
                return max([len(value)] + [longest(v) for v in value])
            return 0

        self.assertLessEqual(longest(PARAMETERS), 201)
        counts = [PARAMETERS["events"][c]["events"] for c in PARAMETERS["classes"]]
        self.assertEqual(sum(counts), 8941)

    def test_bad_scale_is_rejected(self):
        with self.assertRaises(ValueError):
            SimulationConfig(scale=0)


class SchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = simulate(PARAMETERS, SMALL)
        cls.frames = cls.tables["state/frame_features.csv.gz"]
        cls.signatures = cls.tables["state/event_substrate_signatures.csv"]
        cls.onset = cls.tables["onset_windows/onset_window_signatures.csv"]

    def test_event_tables_match_the_singapore_examples(self):
        self.assertEqual(
            self.signatures.columns.tolist(),
            header(EXAMPLES / "event_substrate_signatures.csv"),
        )
        self.assertEqual(
            self.onset.columns.tolist(),
            header(EXAMPLES / "onset_window_signatures.csv"),
        )
        frame_example = set(header(EXAMPLES / "frame_state_table.csv.gz"))
        self.assertLessEqual(set(self.frames.columns), frame_example)

    def test_activity_rule(self):
        """S0 frames: fewer than four segments, zero occupancy and shape."""
        inactive = self.frames["n_active_links"] < MIN_SEGMENTS
        self.assertTrue((self.frames.loc[inactive, "A"] == 0).all())
        self.assertTrue((self.frames.loc[~inactive, "A"] > 0).all())
        self.assertTrue((self.frames.loc[inactive, DESCRIPTORS] == 0).all().all())

    def test_frame_clock(self):
        index = self.frames["frame_index"]
        self.assertTrue(index.between(0, 287).all())
        steps = self.frames.groupby("event_id")["frame_index"].diff().dropna()
        self.assertTrue((steps >= 1).all())
        days = self.frames["event_id"].str[:10]
        self.assertTrue((days == self.frames["day"]).all())
        self.assertTrue(
            self.frames["event_id"].str.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{5}").all()
        )

    def test_event_level_consistency(self):
        grouped = self.frames.groupby("event_id")
        self.assertTrue((grouped["n_active_links"].max() >= MIN_SEGMENTS).all())
        peak = np.expm1(grouped["size"].max())
        extent = grouped["peak_cov_km"].first()
        np.testing.assert_allclose(extent, peak, rtol=1e-5)
        signatures = self.signatures.set_index("event_id")
        self.assertEqual(set(signatures.index), set(grouped.groups))
        self.assertEqual(set(self.onset["event_id"]), set(grouped.groups))
        classes = grouped["dominant_substrate_type"].first()
        self.assertTrue(
            (signatures.loc[classes.index, "dominant_substrate_type"] == classes).all()
        )
        self.assertFalse(
            signatures[["alpha", "centroid_x", "centroid_y", "peak_cov_km"]]
            .isna()
            .any()
            .any()
        )
        hours = pd.to_datetime(signatures["peak_ts"]).dt.hour
        self.assertTrue(hours.between(0, 23).all())

    def test_determinism(self):
        again = simulate(PARAMETERS, SMALL)
        for name, table in self.tables.items():
            pd.testing.assert_frame_equal(table, again[name])


class StateLayerTests(unittest.TestCase):
    def test_adopted_model_returns_the_generating_states(self):
        rng = np.random.default_rng(3)
        frames = simulate_frames(PARAMETERS, SimulationConfig(scale=0.02), rng)
        labelled = label_frames(frames, PARAMETERS["state_model"])
        self.assertTrue((labelled["state"] == frames["generating_state"]).all())


class ExpectedOutputTests(unittest.TestCase):
    def test_expected_output_uses_the_manuscript_states_and_classes(self):
        expected = json.loads(EXPECTED.read_text())
        catalog = pd.read_csv(CATALOG).set_index("state")["state_tag"]
        tags = expected["state_layer"]["state_tags"]
        self.assertEqual(expected["state_layer"]["K"], 5)
        for state in ["S1", "S2", "S3", "S4", "S5"]:
            self.assertEqual(tags[state], catalog[state])
        rows = expected["table2"]["rows"]
        self.assertEqual({r["class"] for r in rows}, set(PARAMETERS["classes"]))
        for section in ("fig3", "fig4", "table2"):
            self.assertIn("manuscript", expected[section])

    def test_compare_ignores_noise_and_reports_changes(self):
        reference = {"a": 0.1234, "b": [1, "S3"], "c": {"d": 2}}
        self.assertEqual(
            compare({"a": 0.12345, "b": [1, "S3"], "c": {"d": 2}}, reference), []
        )
        changed = compare({"a": 0.2, "b": [2, "S4"], "c": {}}, reference)
        self.assertEqual(len(changed), 4)


if __name__ == "__main__":
    unittest.main()
