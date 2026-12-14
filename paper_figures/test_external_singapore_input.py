"""External full-input contract; small examples must never stand in for Singapore."""
from pathlib import Path
import hashlib
import importlib
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
# Support both direct script execution and `python -m unittest` from the root.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


class ExternalSingaporeInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (HERE / "output").mkdir(parents=True, exist_ok=True)

    def input_module(self):
        return importlib.import_module("helpers.singapore_input")

    def test_unset_root_requires_external_full_input(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(FileNotFoundError, "SINGAPORE_DATA_ROOT"):
                self.input_module().resolve_state_table()

    def test_root_resolves_state_subdirectory(self):
        with tempfile.TemporaryDirectory(dir=HERE / "output") as directory:
            state = Path(directory) / "state/frame_state_table.csv.gz"
            state.parent.mkdir()
            state.write_bytes(b"external table fixture")
            with patch.dict(os.environ, {"SINGAPORE_DATA_ROOT": directory}):
                self.assertEqual(self.input_module().resolve_state_table(), state.resolve())

    def test_missing_external_table_does_not_fall_back(self):
        with tempfile.TemporaryDirectory(dir=HERE / "output") as directory:
            with patch.dict(os.environ, {"SINGAPORE_DATA_ROOT": directory}):
                with self.assertRaisesRegex(FileNotFoundError, "state/frame_state_table"):
                    self.input_module().resolve_state_table()

    def test_small_example_fails_full_input_hash_guard(self):
        with tempfile.TemporaryDirectory(dir=HERE / "output") as directory:
            state = Path(directory) / "state/frame_state_table.csv.gz"
            state.parent.mkdir()
            state.write_bytes(b"a small example cannot reproduce the paper")
            with patch.dict(os.environ, {"SINGAPORE_DATA_ROOT": directory}):
                with self.assertRaisesRegex(ValueError, "full Singapore"):
                    self.input_module().require_full_state_table()

    def test_matching_external_hash_is_accepted(self):
        with tempfile.TemporaryDirectory(dir=HERE / "output") as directory:
            state = Path(directory) / "state/frame_state_table.csv.gz"
            state.parent.mkdir()
            state.write_bytes(b"external fixture")
            expected = hashlib.sha256(state.read_bytes()).hexdigest()
            with patch.dict(os.environ, {"SINGAPORE_DATA_ROOT": directory}):
                self.assertEqual(self.input_module().require_full_state_table(
                    expected_sha256=expected), state.resolve())

    def test_full_commands_fail_clearly_without_external_root(self):
        environment = dict(os.environ)
        environment.pop("SINGAPORE_DATA_ROOT", None)
        for script in ("fig3_state_dynamics.py", "fig5_regime_pathways.py",
                       "verify_outputs.py", "run_all.py"):
            with self.subTest(script=script):
                result = subprocess.run([sys.executable, str(HERE / script)],
                                        env=environment, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("SINGAPORE_DATA_ROOT", result.stdout + result.stderr)
                self.assertIn("not bundled", result.stdout + result.stderr)

    def test_fig4_only_verification_needs_no_external_root(self):
        environment = dict(os.environ)
        environment.pop("SINGAPORE_DATA_ROOT", None)
        drawing = subprocess.run([sys.executable,
                                  str(HERE / "fig4_network_configuration.py")],
                                 env=environment, capture_output=True, text=True)
        self.assertEqual(drawing.returncode, 0, drawing.stdout + drawing.stderr)
        result = subprocess.run([sys.executable, str(HERE / "verify_outputs.py"),
                                 "--fig4-only"], env=environment,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Fig. 4", result.stdout)


if __name__ == "__main__":
    unittest.main()
