"""Exercise the public checker against independent miniature result folders."""
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from matplotlib.image import imsave


CHECKER = pathlib.Path(__file__).resolve().parents[1] / "check_reproduction.py"
RUNNER = CHECKER.with_name("run_all.sh")
BASELINES = {
    "out": (
        "ALPHA_IASYM_FIGURE_FACTS.md", "COMPARISON.md", "EVENT_IASYM.md",
        "FIG7B_FACTS.md", "alpha_iasym_figure_facts.json", "cities_summary.csv",
        "event_iasym_cities.csv", "event_iasym_deciles.csv", "event_iasym_summary.json",
        "fig7b_facts.json", "summary.json", "summary_sets.json",
    ),
    "out_skel": ("cities_summary.csv", "summary.json", "summary_sets.json"),
}


class ReproductionCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="nc-cle100-check-")
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        shutil.copy2(CHECKER, self.root / CHECKER.name)
        for prefix in (self.root, self.root / "reference"):
            for sub in ("figs", "out", "out_skel"):
                (prefix / sub).mkdir(parents=True)
            for name in ("fig7", "fig8"):
                imsave(prefix / "figs" / f"{name}.png", np.zeros((2, 2, 4)))
            for sub, names in BASELINES.items():
                for name in names:
                    text = ('{"value": 1.0}\n' if name.endswith(".json") else
                            "city,value\nA,1.0\n" if name.endswith(".csv") else
                            "Sensitivity result\n")
                    (prefix / sub / name).write_text(text)

    def run_checker(self, *args):
        return subprocess.run(
            [sys.executable, str(self.root / CHECKER.name), *args],
            capture_output=True, text=True, check=False, timeout=30,
        )

    def change_png(self):
        imsave(self.root / "figs" / "fig7.png", np.ones((2, 2, 4)))

    def test_complete_matching_outputs_pass(self):
        result = self.run_checker()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_skeleton_result_fails_by_default(self):
        (self.root / "out_skel" / "summary.json").unlink()
        result = self.run_checker()
        self.assertNotEqual(result.returncode, 0, result.stdout)

    def test_missing_sensitivity_comparison_fails_by_default(self):
        (self.root / "out" / "COMPARISON.md").unlink()
        result = self.run_checker()
        self.assertNotEqual(result.returncode, 0, result.stdout)

    def test_missing_reference_root_fails_in_numerical_mode(self):
        shutil.rmtree(self.root / "reference")
        result = self.run_checker("--numerical-only")
        self.assertNotEqual(result.returncode, 0, result.stdout)

    def test_missing_main_reference_directory_fails(self):
        shutil.rmtree(self.root / "reference" / "out")
        result = self.run_checker()
        self.assertNotEqual(result.returncode, 0, result.stdout)

    def test_missing_skeleton_reference_directory_fails(self):
        shutil.rmtree(self.root / "reference" / "out_skel")
        result = self.run_checker()
        self.assertNotEqual(result.returncode, 0, result.stdout)

    def test_empty_reference_directory_fails(self):
        shutil.rmtree(self.root / "reference" / "out")
        (self.root / "reference" / "out").mkdir()
        result = self.run_checker()
        self.assertNotEqual(result.returncode, 0, result.stdout)

    def test_missing_named_reference_baseline_fails(self):
        (self.root / "reference" / "out" / "summary_sets.json").unlink()
        result = self.run_checker()
        self.assertNotEqual(result.returncode, 0, result.stdout)

    def test_default_check_rejects_png_difference(self):
        self.change_png()
        result = self.run_checker()
        self.assertNotEqual(result.returncode, 0, result.stdout)

    def test_numerical_only_explicitly_reports_omitted_png_comparison(self):
        self.change_png()
        result = self.run_checker("--numerical-only")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PNG comparison not performed", result.stdout)

    def test_numerical_only_still_rejects_numeric_difference(self):
        (self.root / "out" / "summary.json").write_text('{"value": 9.0}\n')
        result = self.run_checker("--numerical-only")
        self.assertNotEqual(result.returncode, 0, result.stdout)

    def test_numerical_only_still_requires_sensitivity(self):
        (self.root / "out_skel" / "summary.json").unlink()
        result = self.run_checker("--numerical-only")
        self.assertNotEqual(result.returncode, 0, result.stdout)

    def test_sensitivity_is_excluded_only_with_explicit_flag(self):
        (self.root / "out_skel" / "summary.json").write_text('{"value": 9.0}\n')
        (self.root / "out" / "COMPARISON.md").write_text("Stale result\n")
        result = self.run_checker("--skip-sensitivity")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Sensitivity comparison skipped explicitly", result.stdout)

    def test_explicit_skip_does_not_require_skeleton_reference(self):
        shutil.rmtree(self.root / "reference" / "out_skel")
        shutil.rmtree(self.root / "out_skel")
        result = self.run_checker("--skip-sensitivity")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class RunAllEnvironmentTests(unittest.TestCase):
    def test_inherited_variant_is_cleared_before_every_stage(self):
        with tempfile.TemporaryDirectory(prefix="nc-cle100-runner-") as tmp:
            root = pathlib.Path(tmp)
            shutil.copy2(RUNNER, root / RUNNER.name)
            (root / "data").mkdir()
            (root / "data" / "cities100.csv").write_text("city_dir,city_name\ndemo,Demo\n")
            stub = ('#!/bin/bash\n'
                    'if [ -n "${FIG78_VARIANT+x}" ] || [ -n "${FIG78_NCITY+x}" ]; then\n'
                    '  echo "Unexpected inherited variant"\n'
                    '  exit 9\n'
                    'fi\n')
            for name in ("percity.sh", "aggregate.sh"):
                (root / name).write_text(stub)
            (root / "data_requirements.py").write_text(
                "import pathlib\n"
                "print(pathlib.Path(__file__).parent / 'data' / 'cities100.csv')\n"
            )
            env = dict(os.environ, FIG78_VARIANT="skel", FIG78_NCITY="80", NJOBS="1",
                       PY=sys.executable)
            result = subprocess.run(
                ["bash", str(root / RUNNER.name)], cwd=root, env=env,
                capture_output=True, text=True, check=False, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
