"""Local-network signatures and cycle geometry on small known graphs."""

from __future__ import annotations

import json
import math
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "paper_visuals/pipeline/state"))

import ring_geometry as rg  # noqa: E402
import substrate_signatures as ss  # noqa: E402


def lattice(n: int = 3, step_km: float = 0.1):
    """n x n node lattice with unit links; returns graph, bearings, x, y."""
    node = {(i, j): i * n + j for i in range(n) for j in range(n)}
    start, end, th, x, y = [], [], [], [], []
    for (i, j), a in node.items():
        for di, dj, bearing in ((1, 0, 0.0), (0, 1, math.pi / 2)):
            if (i + di, j + dj) in node:
                start.append(a)
                end.append(node[(i + di, j + dj)])
                th.append(bearing)
                x.append((i + di / 2) * step_km)
                y.append((j + dj / 2) * step_km)
    graph = {
        "length_km": np.full(len(start), step_km),
        "start_node": np.array(start),
        "end_node": np.array(end),
    }
    return graph, np.array(th), np.array(x), np.array(y)


class SubstrateSignatureTests(unittest.TestCase):
    def test_lattice_descriptors(self):
        graph, th, x, y = lattice()
        d = ss.descriptors(np.arange(12), graph, th, x, y)
        self.assertAlmostEqual(d["alpha_raw"], 4 / 13)  # (12 - 9 + 1) / (2*9 - 5)
        self.assertAlmostEqual(d["junc_per_km"], 5 / 1.2)  # 5 junctions over 1.2 km
        self.assertAlmostEqual(d["sig_single_dir"], 0.5)
        self.assertAlmostEqual(d["sig_ortho"], 1.0)
        self.assertAlmostEqual(d["sig_H_theta"], math.log(2) / math.log(36))
        self.assertAlmostEqual(d["sig_elong"], 0.0, places=9)

    def test_bearings_follow_the_segment_direction(self):
        graph = {
            "segments": [[(103.8, 1.3), (103.81, 1.3)], [(103.8, 1.3), (103.8, 1.31)]],
            "mid_lat": [1.3, 1.305],
        }
        np.testing.assert_allclose(ss.link_bearings(graph), [0.0, math.pi / 2])

    def test_mesh_feature_is_capped_and_alpha_is_not(self):
        rows = [
            {"event_id": i, "day": "d", "alpha_raw": a, "junc_per_km": j}
            for i, (a, j) in enumerate(
                [(0.1, 2.0), (0.3, 4.0), (0.25, 8.0), (0.05, 1.0)]
            )
        ]
        table = ss.finish_footprint_table(rows)
        np.testing.assert_allclose(table["sig_mesh"], [0.5, 1.0, 1.0, 0.25])
        np.testing.assert_allclose(table["alpha"], [0.1, 0.3, 0.25, 0.05])


class RingGeometryTests(unittest.TestCase):
    # links 0, 1: paired carriageways between nodes 0 and 1
    # links 2-5: a square on nodes 2-5; link 6: a tail from node 5 to node 6
    START = np.array([0, 1, 2, 3, 4, 5, 5])
    END = np.array([1, 0, 3, 4, 5, 2, 6])
    LENGTH = np.full(7, 0.05)
    X = np.array([0.0, 0.0, 1.05, 1.1, 1.05, 1.0, 0.95])
    Y = np.array([0.0, 0.0, 0.0, 0.05, 0.1, 0.05, 0.05])

    def cycles(self, links):
        return rg.frame_cycles(
            np.array(links), self.START, self.END, self.LENGTH, self.X, self.Y
        )

    def test_paired_carriageways_are_a_multigraph_cycle_only(self):
        b1_multi, b1_simple, ring_len, bbox, _ = self.cycles([0, 1])
        self.assertEqual((b1_multi, b1_simple, ring_len, bbox), (1, 0, 0.0, 0.0))

    def test_enclosing_cycle_keeps_its_ring_and_drops_the_tail(self):
        b1_multi, b1_simple, ring_len, bbox, frame_len = self.cycles([2, 3, 4, 5, 6])
        self.assertEqual((b1_multi, b1_simple), (1, 1))
        self.assertAlmostEqual(ring_len, 0.2)
        self.assertAlmostEqual(bbox, 0.1)
        self.assertAlmostEqual(frame_len, 0.25)

    def test_components_are_counted_together(self):
        b1_multi, b1_simple, *_ = self.cycles([0, 1, 2, 3, 4, 5])
        self.assertEqual((b1_multi, b1_simple), (2, 1))

    def test_reference_supports_the_supplementary_statement(self):
        ref = json.loads(
            (ROOT / "paper_visuals/reference/ring_geometry.json").read_text()
        )
        s2 = ref["by_state"]["S2"]
        self.assertEqual(
            round(s2["ring_bbox_km_median"] * 1000), 14
        )  # median extent 14 m
        self.assertAlmostEqual(1 - s2["frac_of_looped_that_are_real"], 0.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
