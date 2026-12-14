"""Regression checks for the sample-only release boundary."""

from pathlib import Path
import tempfile
import unittest

from scripts.check_data_scope import inspect_table


class DataScopeTests(unittest.TestCase):
    def test_full_input_location_is_forbidden_even_when_small(self):
        rows, error = inspect_table(Path("unused"), "cle100_repro/data/frames/Paris.parquet")
        self.assertIsNone(rows)
        self.assertIn("forbidden", error)

    def test_renamed_large_table_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / "summary.csv"
            table.write_text("id\n" + "1\n" * 5001)
            rows, error = inspect_table(table, "reference/summary.csv")
            self.assertEqual(rows, 5001)
            self.assertIn("release budget", error)

    def test_example_has_smaller_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / "frames.csv"
            table.write_text("id\n" + "1\n" * 1001)
            _, error = inspect_table(table, "study/examples/frames.csv")
            self.assertIn("1000-row", error)

    def test_small_aggregate_is_allowed(self):
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / "summary.csv"
            table.write_text("class,n\norganic,100\n")
            self.assertEqual(inspect_table(table, "reference/summary.csv"), (1, None))


if __name__ == "__main__":
    unittest.main()
