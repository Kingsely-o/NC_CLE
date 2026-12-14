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

    def test_archived_draws_are_the_documented_shuffles(self):
        rows = []
        for klass in ("linear_corridor", "grid_like"):
            rows.extend(transition_events(klass, "S0", "S1", "S1", prefix=klass))
        steps = current_manuscript.table.strict_steps(pd.DataFrame(rows))
        events = steps.groupby("event_id")["klass"].first().to_frame(
            "dominant_substrate_type")
        events["peak_cov_km"] = np.arange(len(events)) + 1.0
        draws = 3
        expected, current = np.random.default_rng(42), np.random.default_rng(42)
        n_events = steps["event_id"].nunique()
        order = np.arange(n_events)
        for _ in range(draws):          # event-label shuffles
            expected.shuffle(order)
        quartile_sizes = pd.qcut(events["peak_cov_km"], 4, labels=False).value_counts().sort_index()
        for _ in range(draws):          # size-stratified shuffles
            for count in quartile_sizes:
                expected.permutation(int(count))
        current_manuscript.advance_archived_rng(current, steps, events, draws)
        self.assertEqual(current.bit_generator.state, expected.bit_generator.state)

    def test_acceptance_inventory(self):
        self.assertEqual(checker.DYNAMICS_FILES,
                         ("current_manuscript.json", "event_dynamics_table.csv"))

    def test_runner_invokes_every_manuscript_producer(self):
        runner = (Path(__file__).parents[1] / "run_all.sh").read_text()
        for module in ("figures.table_irreversibility", "analysis.current_manuscript",
                       "analysis.dwell_asymmetry", "analysis.network_configuration",
                       "analysis.k_sensitivity", "analysis.model_order_battery"):
            self.assertIn(module, runner)

    def test_s3_draws_the_sensitivity_curves_with_manuscript_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            source = Path(__file__).parents[1]
            sensitivity = pd.read_csv(source / "reference/model_order/k_sensitivity.csv")
            sensitivity.to_csv(directory / "k_sensitivity.csv", index=False)
            captured = []
            with patch.object(figS3_model_order, "STATE", source / "data/state"), \
                 patch.object(figS3_model_order, "ROB", directory), \
                 patch.object(figS3_model_order, "OUT", directory), \
                 patch.object(plt.Figure, "savefig", autospec=True,
                              side_effect=lambda figure, *a, **k: captured.append(figure)):
                figS3_model_order.fig_model_order()
            axes = captured[0].axes[1]
            self.assertEqual(len(axes.lines), 5)
            for line, klass in zip(axes.lines, figS3_model_order.ORDER):
                self.assertEqual(list(line.get_ydata()), list(sensitivity[klass]))
            labels = [text.get_text() for text in axes.get_legend().get_texts()]
            self.assertEqual(labels, ["Corridor", "Radial", "Mixed", "Organic", "Gridded"])
            self.assertEqual(axes.get_ylabel(), "distinct states per event")
            self.assertFalse(any(t.get_text() == "p" for t in axes.texts))


if __name__ == "__main__":
    unittest.main()
