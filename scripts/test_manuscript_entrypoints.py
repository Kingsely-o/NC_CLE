"""Current artwork commands reject retired figures and missing full inputs."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from paper_external_figures import render_current_artwork as renderer

ROOT = Path(__file__).resolve().parents[1]
RENDER = ROOT / "paper_external_figures/render_current_artwork.py"


class ManuscriptEntrypointTests(unittest.TestCase):
    def test_sensitivity_environment_cannot_change_current_figure(self):
        inherited = {"CLE100_VARIANT": "skel", "CLE100_NCITY": "80",
                     "FIG78_VARIANT": "skel", "FIG78_NCITY": "90",
                     "CLE100_DATA_ROOT": "/external/full-data"}
        with patch.dict(os.environ, inherited):
            with patch.object(renderer.subprocess, "run") as run:
                run.return_value.returncode = 0
                self.assertEqual(renderer.main([]), 0)
            self.assertEqual(run.call_count, 2)
            for call in run.call_args_list:
                environment = call.kwargs["env"]
                self.assertEqual(environment["CLE100_DATA_ROOT"], "/external/full-data")
                for name in ("CLE100_VARIANT", "CLE100_NCITY",
                             "FIG78_VARIANT", "FIG78_NCITY"):
                    self.assertNotIn(name, environment)
            self.assertEqual(os.environ["CLE100_VARIANT"], "skel")

    def run_render(self, *arguments, env=None):
        return subprocess.run([sys.executable, str(RENDER), *arguments],
                              cwd=tempfile.gettempdir(), env=env,
                              capture_output=True, text=True, timeout=30)

    def test_retired_figure_seven_is_rejected(self):
        result = self.run_render("--figure", "7")
        self.assertEqual(result.returncode, 2)
        self.assertIn("invalid choice", result.stderr)

    def test_default_requires_full_inputs_even_with_reference_artwork(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_render(env=dict(os.environ, CLE100_DATA_ROOT=directory))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CLE100_DATA_ROOT", result.stderr)

    def test_all_selects_current_figure_and_checks_full_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_render("--figure", "all",
                                     env=dict(os.environ, CLE100_DATA_ROOT=directory))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CLE100_DATA_ROOT", result.stderr)


if __name__ == "__main__":
    unittest.main()
