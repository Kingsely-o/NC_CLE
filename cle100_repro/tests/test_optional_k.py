"""Optional figure/facts must work with the current summary's descriptive schema."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class OptionalKTests(unittest.TestCase):
    def test_real_optional_entries_do_not_require_withdrawn_delta_column(self):
        with tempfile.TemporaryDirectory(prefix="cle100-optional-k-") as tmp:
            root = Path(tmp)
            for name in ("config.py", "figstyle.py", "s6f_k_sensitivity_facts.py",
                         "figS_k_sensitivity.py"):
                shutil.copy2(ROOT / name, root / name)
            (root / "out/metrics").mkdir(parents=True)
            (root / "data").mkdir()
            pd.DataFrame([{"city_dir": "Example", "city_name": "Example"}]).to_csv(
                root / "data/cities100.csv", index=False)
            pd.DataFrame([{"city": "Example", "status": "ok", "rank_events": 1,
                           "k_star": 3, "eligible_cg": True}]).to_csv(
                               root / "out/cities_summary.csv", index=False)
            metrics = {"diversity": {}, "phase": {}}
            for k in range(3, 9):
                metrics["diversity"][str(k)] = {"ok": True, "Q": 1.4, "ci": [1.1, 1.8]}
                metrics["phase"][str(k)] = {"ok": True, "delta": 0.02, "ci": [-0.01, 0.04]}
            (root / "out/metrics/Example.json").write_text(json.dumps(metrics))
            env = dict(os.environ, MPLBACKEND="Agg", CLE100_VARIANT="", CLE100_NCITY="100",
                       CLE100_DATA_ROOT=str(root / "data"))
            for name in ("s6f_k_sensitivity_facts.py", "figS_k_sensitivity.py"):
                result = subprocess.run([sys.executable, str(root / name)], cwd=root,
                                        env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue((root / "out/k_sensitivity_facts.json").is_file())
            self.assertTrue((root / "figs/figS_k_sensitivity.png").is_file())


if __name__ == "__main__":
    unittest.main()
