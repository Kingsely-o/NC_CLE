"""Failure-first checks for the Singapore numerical acceptance gate."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from singapore import check_reproduction as check


class ReproductionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference = self.root / "reference"
        self.output = self.root / "output"
        self.figures = self.root / "paper_figures"
        for directory in (self.reference, self.output, self.figures):
            directory.mkdir()

    def fixture(self, *, outputs=True):
        """The expected inventory exists; numerical tests fail before dwell."""
        for name in check.DYNAMICS_FILES:
            reference = self.reference / "dynamics" / name
            reference.parent.mkdir(exist_ok=True)
            payload = ("event_id,value,label\ne1,1.25,test\n" if name.endswith(".csv")
                       else json.dumps({"nested": {"value": 1.25},
                                        "label": "retained"}))
            reference.write_text(payload)
            if outputs:
                output = self.output / "dynamics" / name
                output.parent.mkdir(exist_ok=True)
                output.write_text(payload)
        for relative in ("downstream/dwell_asymmetry.json", "table2_display.json"):
            path = self.reference / relative
            path.parent.mkdir(exist_ok=True)
            path.write_text("{}")

    def run_check(self):
        return check.check_reproduction(
            reference_dir=self.reference, output_dir=self.output,
            figure_output_dir=self.figures)

    def complete_fixture(self):
        self.fixture()
        dwell = {"dwell_by_state": {"S1": {"mean_minutes": 13.1}},
                 "supported_rows": [f"S{i}" for i in range(6)],
                 "I_asym_row_avg_tv": 0.068,
                 "reversal_residual_row_avg_tv": 0.029,
                 "L_rec_expected_steps_to_S0": {"S1": 6.63}}
        (self.reference / "downstream/dwell_asymmetry.json").write_text(
            json.dumps(dwell))
        (self.output / "downstream").mkdir()
        (self.output / "downstream/dwell_asymmetry.json").write_text(json.dumps(dwell))
        figure = {
            "formation_counts": [
                [110070, 3440, 619, 11677, 3185, 24],
                [2437, 11618, 554, 3654, 1386, 110],
                [397, 491, 13567, 773, 351, 560],
                [6771, 3711, 970, 55526, 7756, 2166],
                [1471, 1366, 386, 7323, 22170, 912],
                [2, 70, 520, 1358, 632, 30363]],
            "recovery_counts": [
                [120637, 2741, 863, 7469, 1712, 0],
                [3553, 10642, 384, 3693, 1268, 63],
                [1109, 474, 14002, 916, 283, 381],
                [12497, 3476, 789, 45511, 6131, 1030],
                [3384, 1291, 237, 6647, 16239, 397],
                [16, 84, 410, 1840, 703, 19388]],
            "formation_transition_count": 308386,
            "recovery_transition_count": 290260,
            "supported_source_states": [f"S{i}" for i in range(6)],
            "I_asym": 0.06839715446995671,
            "empirical_reversal_distance": 0.02940370057567342,
            "expected_sampling_steps_to_S0": {"S1": 6.62943224208068},
        }
        (self.figures / "fig3_transition_summary.json").write_text(json.dumps(figure))
        table_reference = check.load_json(
            Path(__file__).parents[1] / "reference/table2_display.json")
        (self.reference / "table2_display.json").write_text(json.dumps(table_reference))
        table = {"common_rows": table_reference["common_rows"],
                 "table_rows": [], "assembly": {}}
        for expected in table_reference["rows"]:
            common = float(expected["I_common_rows"])
            adjusted = float(expected["I_common_minus_null"])
            row = {"I_All": float(expected["I_class_supported"]),
                   "I_CI95": [float(v) for v in expected["ci95"]],
                   "supported_rows": [f"S{i}" for i in range(expected["n_supported_rows"])],
                   "n_supported_rows": expected["n_supported_rows"],
                   "n_transitions": expected["n_transitions"],
                   "I_common_rows": common, "null_mean": common - adjusted,
                   "I_common_minus_null": adjusted, "n_null_draws": 200,
                   }
            for destination, source in (("rise", "formation_pathway"),
                                        ("fall", "recovery_pathway")):
                states = expected[source]
                row[destination] = [[a, b, 0.5] for a, b in zip(states, states[1:])]
            table["assembly"][expected["class"]] = row
            table["table_rows"].append({
                "class": expected["class"],
                "label": {"linear_corridor": "Corridor", "radial": "Radial",
                          "mixed_chaotic": "Mixed", "organic": "Organic",
                          "grid_like": "Gridded"}[expected["class"]],
                "formation_pathway": expected["formation_pathway"],
                "recovery_pathway": expected["recovery_pathway"],
                "supported_rows": row["supported_rows"],
                "n_supported_rows": row["n_supported_rows"],
                "n_transitions": row["n_transitions"],
                "I_class_supported": row["I_All"],
                "ci95_lower": row["I_CI95"][0], "ci95_upper": row["I_CI95"][1],
                "I_common_rows": common, "permutation_baseline": common - adjusted,
                "I_common_minus_null": adjusted,
                "I_common_minus_null_display": expected["I_common_minus_null"],
            })
        (self.output / "figures").mkdir()
        (self.output / "figures/table2_irreversibility.json").write_text(json.dumps(table))
        csv_rows = []
        for original in table["table_rows"]:
            row = original.copy()
            for key in ("formation_pathway", "recovery_pathway"):
                row[key] = " -> ".join(row[key])
            row["supported_rows"] = ", ".join(row["supported_rows"])
            csv_rows.append(row)
        with (self.output / "figures/table2_irreversibility.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
        plotted = Path(__file__).parents[2] / "paper_figures/data/fig4"
        (self.output / "figures/fig4").mkdir()
        for name in check.FIG4_FILES:
            (self.output / "figures/fig4" / name).write_bytes((plotted / name).read_bytes())
        for folder in (self.reference, self.output):
            (folder / "model_order").mkdir(exist_ok=True)
            (folder / "model_order/k_sensitivity.csv").write_text(
                "K,linear_corridor,grid_like,monotone\n5,1.902,2.567,True\n")
            (folder / "model_order/model_order_battery.json").write_text(
                json.dumps({"winners": {"silhouette": 3}, "K5": {"silhouette": 0.2497}}))

    def test_empty_reference_is_a_failure(self):
        with self.assertRaisesRegex(check.ReproductionError, "reference"):
            self.run_check()

    def test_missing_output_is_a_failure(self):
        self.fixture(outputs=False)
        with self.assertRaisesRegex(check.ReproductionError, "output"):
            self.run_check()

    def test_nested_numerical_drift_is_a_failure(self):
        self.fixture()
        path = self.output / "dynamics" / check.DYNAMICS_FILES[0]
        path.write_text(json.dumps({"nested": {"value": 1.251},
                                    "label": "retained"}))
        with self.assertRaisesRegex(check.ReproductionError, "nested.value"):
            self.run_check()

    def test_nan_output_is_a_failure(self):
        self.fixture()
        path = self.output / "dynamics" / check.DYNAMICS_FILES[0]
        path.write_text('{"nested":{"value":NaN},"label":"retained"}')
        with self.assertRaisesRegex(check.ReproductionError, "finite|NaN"):
            self.run_check()

    def test_infinity_hidden_in_json_overflow_is_a_failure(self):
        self.fixture()
        path = self.output / "dynamics" / check.DYNAMICS_FILES[0]
        path.write_text('{"nested":{"value":1e999},"label":"retained"}')
        with self.assertRaisesRegex(check.ReproductionError, "finite"):
            self.run_check()

    def test_tolerance_and_non_numeric_values(self):
        check.compare_values({"x": [1.0, 0.0], "label": "same"},
                             {"x": [1.0000005, 5e-10], "label": "same"})
        with self.assertRaises(check.ReproductionError):
            check.compare_values({"label": "formation"}, {"label": "growth"})
        with self.assertRaises(check.ReproductionError):
            check.compare_values({"value": True}, {"value": 1})
        with self.assertRaises(check.ReproductionError):
            check.compare_values({"x": 1}, {})

    def test_complete_fixture_passes(self):
        self.complete_fixture()
        report = self.run_check()
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["checked_outputs"]), 12)

    def test_dwell_transition_drift_is_a_failure(self):
        self.complete_fixture()
        reference = self.reference / "downstream/dwell_asymmetry.json"
        value = check.load_json(reference)
        value["I_asym_row_avg_tv"] = 0.08
        reference.write_text(json.dumps(value))
        with self.assertRaisesRegex(check.ReproductionError, "I_asym_row_avg_tv"):
            self.run_check()

    def test_unlisted_reference_file_is_not_a_requirement(self):
        self.complete_fixture()
        (self.reference / "dynamics/unlisted.json").write_text('{"other":NaN}')
        self.assertTrue(self.run_check()["passed"])

    def test_fig4_input_drift_is_a_failure(self):
        self.complete_fixture()
        path = self.output / "figures/fig4/summary.csv"
        path.write_text(path.read_text().replace("631", "632", 1))
        with self.assertRaisesRegex(check.ReproductionError, "summary.csv"):
            self.run_check()

    def test_k_sensitivity_drift_is_a_failure(self):
        self.complete_fixture()
        (self.output / "model_order/k_sensitivity.csv").write_text(
            "K,linear_corridor,grid_like,monotone\n5,1.903,2.567,True\n")
        with self.assertRaisesRegex(check.ReproductionError, "k_sensitivity"):
            self.run_check()

    def test_missing_battery_is_a_failure(self):
        self.complete_fixture()
        (self.output / "model_order/model_order_battery.json").unlink()
        with self.assertRaisesRegex(check.ReproductionError, "Missing output.*battery"):
            self.run_check()

    def test_output_columns_may_be_a_subset_of_the_event_reference(self):
        reference = self.root / "reference.csv"
        output = self.root / "output.csv"
        reference.write_text("event_id,value,extra\ne1,1.0,9\n")
        output.write_text("event_id,value\ne1,1.0\n")
        check.compare_csv(reference, output, output_columns_only=True)
        output.write_text("event_id,value,unknown\ne1,1.0,2\n")
        with self.assertRaisesRegex(check.ReproductionError, "absent from the reference"):
            check.compare_csv(reference, output, output_columns_only=True)

    def test_missing_late_output_is_a_failure(self):
        self.complete_fixture()
        (self.output / "figures/table2_irreversibility.json").unlink()
        with self.assertRaisesRegex(check.ReproductionError, "Missing output.*table2"):
            self.run_check()

    def test_dwell_time_drift_is_a_failure(self):
        self.complete_fixture()
        path = self.output / "downstream/dwell_asymmetry.json"
        value = check.load_json(path)
        value["dwell_by_state"]["S1"]["mean_minutes"] = 13.2
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(check.ReproductionError, "dwell_by_state"):
            self.run_check()

    def test_table2_drift_is_a_failure(self):
        self.complete_fixture()
        path = self.output / "figures/table2_irreversibility.json"
        value = check.load_json(path)
        value["assembly"]["organic"]["I_All"] = 0.07
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(check.ReproductionError, "Table2.display"):
            self.run_check()

    def test_table2_export_rows_drift_is_a_failure(self):
        self.complete_fixture()
        path = self.output / "figures/table2_irreversibility.json"
        value = check.load_json(path)
        value["table_rows"][0]["n_transitions"] = -999
        value["table_rows"][0]["I_class_supported"] = 999
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(check.ReproductionError, "Table2.table_rows"):
            self.run_check()

    def test_table2_csv_is_required(self):
        self.complete_fixture()
        (self.output / "figures/table2_irreversibility.csv").unlink()
        with self.assertRaisesRegex(check.ReproductionError, "Missing output.*csv"):
            self.run_check()

    def test_table2_csv_drift_is_a_failure(self):
        self.complete_fixture()
        path = self.output / "figures/table2_irreversibility.csv"
        path.write_text(path.read_text().replace("18686", "99999"))
        with self.assertRaisesRegex(check.ReproductionError, "Table2.CSV"):
            self.run_check()

    def test_fig3_raw_drift_is_not_hidden_by_three_digit_display(self):
        self.complete_fixture()
        path = self.figures / "fig3_transition_summary.json"
        value = check.load_json(path)
        value["I_asym"] = 0.06849  # Still displays 0.068.
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(check.ReproductionError, "Fig3.I_asym"):
            self.run_check()

    def test_full_input_hashes_can_use_external_data_root(self):
        external = self.root / "private_data"
        (external / "state").mkdir(parents=True)
        (external / "state/input.csv").write_bytes(b"abc")
        manifest = self.root / "data_manifest.json"
        manifest.write_text(json.dumps({"files": {"state/input.csv": {
            "bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}}}))
        verified = check.verify_inputs(manifest, data_root=external)
        self.assertEqual(len(verified["files"]), 1)
        (external / "state/input.csv").write_bytes(b"def")
        with self.assertRaisesRegex(check.ReproductionError, "SHA256"):
            check.verify_inputs(manifest, data_root=external)

    def test_event_reference_can_be_supplied_externally(self):
        self.complete_fixture()
        external = self.root / "private_event_reference.csv"
        (self.reference / "dynamics/event_dynamics_table.csv").rename(external)
        report = check.check_reproduction(
            reference_dir=self.reference, output_dir=self.output,
            figure_output_dir=self.figures, event_reference=external)
        self.assertTrue(report["passed"])

    def test_csv_aligns_event_ids_and_compares_numeric_cells(self):
        reference = self.root / "expected.csv"
        output = self.root / "actual.csv"
        reference.write_text("event_id,value,label\ne1,1.25,A\ne2,,B\n")
        output.write_text("label,value,event_id\nB,,e2\nA,1.2500001,e1\n")
        check.compare_csv(reference, output)
        output.write_text("event_id,value,label\ne1,1.251,A\ne2,,B\n")
        with self.assertRaises(check.ReproductionError):
            check.compare_csv(reference, output)
        output.write_text("event_id,value,label\ne1,NaN,A\ne2,,B\n")
        with self.assertRaisesRegex(check.ReproductionError, "finite"):
            check.compare_csv(reference, output)


if __name__ == "__main__":
    unittest.main()
