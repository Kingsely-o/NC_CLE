"""The published examples run alone and cannot enter the full analysis."""

import os
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]


class DemoTests(unittest.TestCase):
    def test_missing_full_data_refuses_before_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            environment = os.environ.copy()
            environment["SINGAPORE_DATA_ROOT"] = directory
            # A broken preflight must never start a costly real analysis here.
            environment["PYTHON"] = "/usr/bin/true"
            result = subprocess.run(
                ["bash", str(HERE / "run_all.sh"), "--analysis-only"],
                env=environment, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SINGAPORE_DATA_ROOT", result.stderr)
        self.assertIn("singapore.demo", result.stderr)

    def test_sample_has_ten_complete_events_and_five_classes(self):
        from singapore.demo import describe_example

        report = describe_example()
        self.assertEqual(report["n_events"], 10)
        self.assertEqual(set(report["class_counts"].values()), {2})
        self.assertEqual(len(report["class_counts"]), 5)
        self.assertEqual(len(report["events"]), 10)
        self.assertEqual(report["n_frames"], sum(event["n_frames"]
                                                for event in report["events"]))
        for event in report["events"]:
            self.assertGreater(event["n_active_frames"], 0)
            self.assertGreaterEqual(event["dominance_share"], 0)
            self.assertLessEqual(event["dominance_share"], 1)
            self.assertGreaterEqual(event["distinct_active_states"], 1)
        self.assertEqual(report["scope"], "ten-event descriptive example; not full-paper reproduction")

    def test_seven_existing_sample_files_cannot_start_full_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            data_root = Path(directory)
            manifest = json.loads((HERE / "data_manifest.json").read_text())
            for relative in manifest["files"]:
                destination = data_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.name in {"state_catalog.csv", "k_selection.csv",
                                        "transition_probabilities.csv"}:
                    source = HERE / "data/state" / destination.name
                elif destination.name == "frame_features.csv.gz":
                    source = HERE / "examples/frame_state_table.csv.gz"
                else:
                    source = HERE / "examples" / destination.name
                shutil.copyfile(source, destination)
            environment = os.environ.copy()
            environment["SINGAPORE_DATA_ROOT"] = str(data_root)
            environment["PYTHON"] = sys.executable
            result = subprocess.run(
                ["bash", str(HERE / "run_all.sh"), "--analysis-only"],
                env=environment, capture_output=True, text=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Running analysis.", result.stdout)
        self.assertNotIn("reproduction complete", result.stdout)
        self.assertRegex(result.stderr, "Input (size|SHA256) differs")

    def test_seven_correct_size_but_tampered_files_cannot_start_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            data_root = Path(directory)
            manifest = json.loads((HERE / "data_manifest.json").read_text())
            for relative, expected in manifest["files"].items():
                destination = data_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("wb") as handle:
                    handle.truncate(expected["bytes"])
            environment = os.environ.copy()
            environment["SINGAPORE_DATA_ROOT"] = str(data_root)
            environment["PYTHON"] = sys.executable
            result = subprocess.run(
                ["bash", str(HERE / "run_all.sh"), "--analysis-only"],
                env=environment, capture_output=True, text=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Running analysis.", result.stdout)
        self.assertIn("Input SHA256 differs", result.stderr)

    def assert_formal_figure_rejects_examples(self, module):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "formal_figures"
            environment = os.environ.copy()
            environment["CLE_STATE"] = str(HERE / "examples")
            environment["CLE_FIGURES"] = str(output)
            result = subprocess.run(
                [sys.executable, "-m", f"singapore.{module}"],
                cwd=HERE.parent, env=environment, capture_output=True,
                text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists(), "Formal output must not be created from examples")
        self.assertRegex(result.stderr, "Input (size|SHA256) differs")

    def test_formal_s1_rejects_sample_frame_table(self):
        self.assert_formal_figure_rejects_examples("figS1_descriptor_correlation")

    def test_formal_s5_rejects_sample_event_signatures(self):
        self.assert_formal_figure_rejects_examples("figS5_network_calibration")


if __name__ == "__main__":
    unittest.main()
