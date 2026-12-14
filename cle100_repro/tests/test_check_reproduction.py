"""Exercise the public checker against independent miniature result folders."""
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from matplotlib.image import imsave


CHECKER = pathlib.Path(__file__).resolve().parents[1] / "check_reproduction.py"
BASELINES = ("cities_summary.csv", "fig6d_class_summary.csv",
             "summary.json", "supplementary_table6.csv")


class ReproductionCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="nc-cle100-check-")
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        shutil.copy2(CHECKER, self.root / CHECKER.name)
        for prefix in (self.root, self.root / "reference"):
            for sub in ("figs", "out"):
                (prefix / sub).mkdir(parents=True)
            imsave(prefix / "figs" / "fig6.png", np.zeros((2, 2, 4)))
            for name in BASELINES:
                text = '{"value": 1.0}\n' if name.endswith(".json") else "city,value\nA,1.0\n"
                (prefix / "out" / name).write_text(text)

    def run_checker(self, *args):
        return subprocess.run(
            [sys.executable, str(self.root / CHECKER.name), *args],
            capture_output=True, text=True, check=False, timeout=30,
        )

    def test_complete_matching_outputs_pass(self):
        result = self.run_checker()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_every_named_output_is_required(self):
        for name in BASELINES:
            with self.subTest(name=name):
                path = self.root / "out" / name
                text = path.read_text()
                path.unlink()
                self.assertNotEqual(self.run_checker().returncode, 0)
                path.write_text(text)

    def test_every_named_reference_is_required(self):
        for name in BASELINES:
            with self.subTest(name=name):
                path = self.root / "reference" / "out" / name
                text = path.read_text()
                path.unlink()
                self.assertNotEqual(self.run_checker("--numerical-only").returncode, 0)
                path.write_text(text)

    def test_missing_reference_root_fails_in_numerical_mode(self):
        shutil.rmtree(self.root / "reference")
        self.assertNotEqual(self.run_checker("--numerical-only").returncode, 0)

    def test_missing_current_figure_fails_cleanly(self):
        (self.root / "figs" / "fig6.png").unlink()
        result = self.run_checker()
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Traceback", result.stderr)

    def test_default_check_rejects_png_difference(self):
        imsave(self.root / "figs" / "fig6.png", np.ones((2, 2, 4)))
        self.assertNotEqual(self.run_checker().returncode, 0)

    def test_numerical_only_explicitly_reports_omitted_png_comparison(self):
        imsave(self.root / "figs" / "fig6.png", np.ones((2, 2, 4)))
        result = self.run_checker("--numerical-only")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PNG comparison not performed", result.stdout)

    def test_numerical_only_still_rejects_numeric_difference(self):
        (self.root / "out" / "summary.json").write_text('{"value": 9.0}\n')
        self.assertNotEqual(self.run_checker("--numerical-only").returncode, 0)

    def test_table_text_difference_is_rejected(self):
        (self.root / "out" / "supplementary_table6.csv").write_text("city,value\nB,1.0\n")
        self.assertNotEqual(self.run_checker("--numerical-only").returncode, 0)


if __name__ == "__main__":
    unittest.main()
