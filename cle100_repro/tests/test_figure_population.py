"""A redraw must reject missing or truncated city outputs before plotting."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figstyle


class FigurePopulationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="cle100-figure-population-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "event_iasym").mkdir()
        pd.DataFrame([
            {"city": "A", "status": "ok", "rank_events": 1, "n_events": 2},
            {"city": "B", "status": "ok", "rank_events": 2, "n_events": 1},
        ]).to_csv(self.root / "cities_summary.csv", index=False)
        self.a = pd.DataFrame({"city": ["A", "A"], "day": ["2026-02-02"] * 2,
                               "cles_id": [1, 2], "cls": ["Corridor", "Organic"],
                               "I": [0.5, float("nan")]})
        self.b = pd.DataFrame({"city": ["B"], "day": ["2026-02-02"],
                               "cles_id": [1], "cls": ["Gridded"], "I": [0.25]})
        self.a.to_parquet(self.root / "event_iasym/A.parquet", index=False)
        self.b.to_parquet(self.root / "event_iasym/B.parquet", index=False)
        self.patch = patch.object(figstyle.C, "OUT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_complete_population_filters_only_after_accounting(self):
        result = figstyle.load_event_class_iasym()
        self.assertEqual(list(result.city), ["A", "B"])
        self.assertEqual(list(result.I), [0.5, 0.25])

    def test_missing_city_output_fails(self):
        (self.root / "event_iasym/B.parquet").unlink()
        with self.assertRaises(FileNotFoundError):
            figstyle.load_event_class_iasym()

    def test_truncated_city_output_fails_before_index_filter(self):
        self.a.iloc[:1].to_parquet(self.root / "event_iasym/A.parquet", index=False)
        with self.assertRaises(ValueError):
            figstyle.load_event_class_iasym()

    def test_wrong_city_label_fails(self):
        self.b.assign(city="A").to_parquet(self.root / "event_iasym/B.parquet", index=False)
        with self.assertRaises(ValueError):
            figstyle.load_event_class_iasym()


if __name__ == "__main__":
    unittest.main()
