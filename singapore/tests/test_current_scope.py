"""Guard the current manuscript's descriptive output and figure scope."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from singapore import check_reproduction as checker
from singapore import figS3_model_order
from analysis import current_manuscript
from analysis import asymmetry_class_contrasts as historical_contrasts
from singapore.tests.test_table2 import transition_events


class CurrentScopeTests(unittest.TestCase):
    def test_occupancy_strata_use_unpaired_observed_means(self):
        events = pd.DataFrame({
            "dominant_substrate_type": ["linear_corridor", "grid_like"] * 8,
            "dominance_share": [1.0, 0.25] * 8,
            "repertoire": [2.0, 3.0] * 8,
            "occ_disc_0.5": list(range(16)),
        })
        strata = current_manuscript.occupancy_quartiles(events)
        self.assertEqual(set(strata), {"Q1", "Q2", "Q3", "Q4"})
        for means in strata.values():
            self.assertEqual(means["corridor_minus_gridded_pp"], 75.0)
            self.assertEqual(means["linear_corridor"]["n_events"], 2)
            self.assertEqual(means["grid_like"]["distinct_states"], 3.0)
            self.assertNotIn("p", means)

    def test_joint_phase_bootstrap_preserves_identical_class_transitions(self):
        rows = []
        for klass in current_manuscript.table.CLASSES:
            rows.extend(transition_events(klass, "S0", "S1", "S1", prefix=klass))
        steps = current_manuscript.table.strict_steps(pd.DataFrame(rows))
        report = {"common_rows": ["S0"], "assembly": {
            klass: {"I_common_minus_null": 0.0}
            for klass in current_manuscript.table.CLASSES}}
        contrasts = current_manuscript.phase_contrasts(
            steps, report, draws=4, archived_draws=0)
        self.assertEqual(len(contrasts), 6)
        for result in contrasts.values():
            self.assertEqual(result["difference"], 0.0)
            self.assertEqual(result["ci95_joint_day_bootstrap"], [0.0, 0.0])
            self.assertEqual(result["baseline_adjusted_difference"], 0.0)

    def test_skipped_tests_preserve_the_historical_rng_state(self):
        rows = []
        for klass in ("linear_corridor", "grid_like"):
            rows.extend(transition_events(klass, "S0", "S1", "S1", prefix=klass))
        steps = current_manuscript.table.strict_steps(pd.DataFrame(rows))
        events = steps.groupby("event_id")["klass"].first().to_frame(
            "dominant_substrate_type")
        events["peak_cov_km"] = np.arange(len(events)) + 1.0
        original, current = np.random.default_rng(42), np.random.default_rng(42)
        with patch.object(historical_contrasts, "BOOTSTRAP_DRAWS", 4), \
             patch.object(historical_contrasts, "PERMUTATION_DRAWS", 3):
            historical_contrasts.pair_contrast(
                steps, events, "linear_corridor", "grid_like", [0], original)
        for _ in range(4):
            current.choice(1, 1, replace=True)
        current_manuscript.advance_archived_rng(current, steps, events, 3)
        self.assertEqual(current.bit_generator.state, original.bit_generator.state)

    def test_acceptance_inventory_excludes_removed_analyses(self):
        self.assertEqual(checker.DYNAMICS_FILES,
                         ("current_manuscript.json", "event_dynamics_table.csv"))

    def test_current_runner_does_not_invoke_historical_modules(self):
        runner = (Path(__file__).parents[1] / "run_all.sh").read_text()
        for removed in ("occupancy_matching", "asymmetry_class_contrasts",
                        "glm_robustness", "regime_dominance_tests"):
            self.assertNotIn(removed, runner)
        self.assertIn("analysis.current_manuscript", runner)

    def test_s3_preserves_curves_without_p_value_annotations(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            source = Path(__file__).parents[1]
            sensitivity = pd.read_csv(source / "reference/model_order/k_sensitivity.csv")
            # Dropping the obsolete column must still allow a complete redraw.
            sensitivity.drop(columns="p_linear_lt_grid").to_csv(
                directory / "k_sensitivity.csv", index=False)
            captured = []
            with patch.object(figS3_model_order, "STATE", source / "data/state"), \
                 patch.object(figS3_model_order, "ROB", directory), \
                 patch.object(figS3_model_order, "OUT", directory), \
                 patch.object(plt.Figure, "savefig", autospec=True,
                              side_effect=lambda figure, *a, **k: captured.append(figure)):
                figS3_model_order.fig_model_order()
            figure = captured[0]
            axes = figure.axes[1]
            self.assertEqual(len(axes.lines), 5)
            for line, klass in zip(axes.lines, figS3_model_order.ORDER):
                self.assertEqual(list(line.get_ydata()), list(sensitivity[klass]))
            self.assertFalse(any(t.get_text() == "p" for t in axes.texts))


if __name__ == "__main__":
    unittest.main()
