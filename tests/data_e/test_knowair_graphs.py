from __future__ import annotations

import unittest

import numpy as np

from src.data_e.knowair_graphs import (
    build_dynamic_wind_graph,
    build_static_adjacency,
    compute_window_starts,
    validate_window_bounds,
)


class KnowAirGraphTests(unittest.TestCase):
    def test_wind_east_connects_western_sender_to_eastern_receiver(self) -> None:
        coordinates = np.asarray(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
            ],
            dtype=np.float64,
        )
        u = np.asarray([10.0, 10.0, 10.0], dtype=np.float64)
        v = np.asarray([0.0, 0.0, 0.0], dtype=np.float64)
        graph = build_dynamic_wind_graph(
            coordinates,
            u,
            v,
            cone_degrees=45.0,
            cutoff_km=300.0,
        )
        self.assertEqual(int(graph[0, 1]), 1)
        self.assertEqual(int(graph[1, 0]), 0)
        np.testing.assert_array_equal(np.diag(graph), np.ones(3, dtype=np.uint8))

    def test_cone_and_distance_cutoff_and_self_loops(self) -> None:
        coordinates = np.asarray(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 4.0],
            ],
            dtype=np.float64,
        )
        u = np.asarray([10.0, 10.0, 10.0], dtype=np.float64)
        v = np.asarray([0.0, 0.0, 0.0], dtype=np.float64)
        graph = build_dynamic_wind_graph(
            coordinates,
            u,
            v,
            cone_degrees=45.0,
            cutoff_km=300.0,
        )
        self.assertEqual(int(graph[0, 1]), 1)
        self.assertEqual(int(graph[0, 2]), 0)
        np.testing.assert_array_equal(np.diag(graph), np.ones(3, dtype=np.uint8))

    def test_static_graph_is_symmetric_and_cuts_off_at_300_km(self) -> None:
        coordinates = np.asarray(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [0.0, 2.0],
                [0.0, 10.0],
            ],
            dtype=np.float64,
        )
        graph, sigma, density = build_static_adjacency(
            coordinates,
            cutoff_km=300.0,
        )
        self.assertEqual(graph.dtype, np.float32)
        np.testing.assert_allclose(graph, graph.T, rtol=0.0, atol=0.0)
        np.testing.assert_array_equal(np.diag(graph), np.ones(4, dtype=np.float32))
        self.assertGreater(sigma, 0.0)
        self.assertLess(density, 1.0)
        self.assertEqual(float(graph[0, 3]), 0.0)
        self.assertEqual(float(graph[1, 3]), 0.0)
        self.assertEqual(float(graph[2, 3]), 0.0)
        self.assertGreater(float(graph[0, 1]), 0.0)
        self.assertLess(float(graph[0, 1]), 1.0)
        self.assertGreater(float(graph[0, 2]), 0.0)
        self.assertLess(float(graph[0, 2]), 1.0)


class KnowAirSplitBoundaryTests(unittest.TestCase):
    def test_tiny_synthetic_array_never_crosses_split_or_none(self) -> None:
        labels = np.asarray(
            ["train"] * 20 + ["none"] * 2 + ["val"] * 20,
            dtype=str,
        )
        train_starts = compute_window_starts(20, 8, 8)
        train_report = validate_window_bounds(
            20,
            labels[:20],
            8,
            8,
            "train",
        )
        val_starts = compute_window_starts(20, 8, 8)
        val_report = validate_window_bounds(
            20,
            labels[-20:],
            8,
            8,
            "val",
        )
        self.assertEqual(train_starts.size, 5)
        self.assertEqual(val_starts.size, 5)
        self.assertTrue(train_report["crossed_split_boundary"])
        self.assertFalse(train_report["touches_none"])
        self.assertTrue(val_report["crossed_split_boundary"])
        self.assertFalse(val_report["touches_none"])


if __name__ == "__main__":
    unittest.main()
