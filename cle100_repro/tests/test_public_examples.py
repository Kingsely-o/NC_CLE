"""The public examples must not be mistaken for the complete analysis inputs."""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[1]


class PublicExamplesTests(unittest.TestCase):
    def run_python(self, *args, data_root=None):
        env = os.environ.copy()
        if data_root is not None:
            env["CLE100_DATA_ROOT"] = str(data_root)
        return subprocess.run(
            [sys.executable, *args], cwd=ROOT, env=env,
            capture_output=True, text=True, check=False, timeout=30,
        )

    def test_external_data_root_is_used_by_scientific_configuration(self):
        with tempfile.TemporaryDirectory(prefix="cle100-external-") as tmp:
            result = self.run_python(
                "-c", "import config; print(config.DATA)", data_root=tmp,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(pathlib.Path(result.stdout.strip()), pathlib.Path(tmp).resolve())

    def test_demo_explicitly_limits_its_claim(self):
        result = self.run_python(str(ROOT / "demo.py"))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["scope"], "example_only")
        self.assertIs(report["full_reproduction"], False)
        self.assertIs(report["state_model_fitted"], False)
        self.assertEqual(len(report["cities"]), 2)
        for city in report["cities"].values():
            self.assertEqual(city["events"], 10)
            self.assertEqual(
                city["descriptor_columns"],
                ["size", "frag", "solidity", "elong", "branchy", "loops"],
            )
            self.assertTrue(city["state_trajectory_input_preview"])

    def test_every_example_event_is_complete_and_has_two_network_tables(self):
        cities = pd.read_csv(ROOT / "examples" / "cities.csv")
        self.assertEqual(len(cities), 2)
        for city in cities.city_dir:
            fr = pd.read_parquet(ROOT / "examples" / "frames" / f"{city}.parquet")
            groups = fr.groupby(["day", "cles_id"])
            self.assertEqual(groups.ngroups, 10)
            self.assertTrue((groups.size() == groups.n_active.first()).all())
            keys = set(groups.groups)
            for folder in ("substrate", "substrate_skel"):
                table = pd.read_parquet(ROOT / "examples" / folder / f"{city}.parquet")
                self.assertEqual(len(table), 10)
                self.assertEqual(set(zip(table.day, table.cles_id)), keys)

    def test_only_six_small_example_parquets_remain_public(self):
        result = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "--cached", "--others",
             "--exclude-standard", "--", "*.parquet"],
            capture_output=True, text=True, check=True, timeout=30,
        )
        paths = [ROOT / name for name in result.stdout.splitlines()]
        self.assertEqual(len(paths), 6)
        self.assertTrue(all(p.is_relative_to(ROOT / "examples") for p in paths))

    def test_preflight_rejects_examples_as_complete_data(self):
        result = self.run_python(
            str(ROOT / "data_requirements.py"), data_root=ROOT / "examples",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Full 100-city inputs", result.stderr)
        self.assertIn("example", result.stderr.lower())

    def test_full_runner_refuses_subset_before_scheduling(self):
        with tempfile.TemporaryDirectory(prefix="cle100-runner-inputs-") as tmp:
            root = pathlib.Path(tmp)
            for name in ("run_all.sh", "config.py", "data_requirements.py"):
                if (ROOT / name).exists():
                    shutil.copy2(ROOT / name, root / name)
            (root / "data").mkdir()
            for name in ("cities100.csv", "full_input_manifest.json"):
                shutil.copy2(ROOT / "data" / name, root / "data" / name)
            for name in ("percity.sh", "aggregate.sh"):
                (root / name).write_text('#!/bin/bash\ntouch scheduled\n')
            env = dict(os.environ, PY=sys.executable, NJOBS="1",
                       CLE100_DATA_ROOT=str(ROOT / "examples"))
            result = subprocess.run(
                ["bash", str(root / "run_all.sh")], cwd=root, env=env,
                capture_output=True, text=True, check=False, timeout=30,
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse((root / "scheduled").exists())


if __name__ == "__main__":
    unittest.main()
