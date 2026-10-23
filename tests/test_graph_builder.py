import unittest

import numpy as np
import torch

from scripts.build_variants import reconstruct_wind_graphs
from src.engine.graph_builder import (
    adjacency_to_edge_index,
    batched_adjacency_to_edge_index,
)


class GraphBuilderTests(unittest.TestCase):
    def test_wind_graph_is_directed_and_recomputed_each_timestep(self) -> None:
        # The northern station is upwind for a northerly wind (0 degrees from).
        stations = np.array([[24.9, 67.0], [24.8, 67.0]], dtype=np.float64)
        wind_from = np.array([[0.0, 0.0], [180.0, 180.0]], dtype=np.float64)

        graphs = reconstruct_wind_graphs(stations, wind_from)

        self.assertEqual(graphs.shape, (2, 2, 2))
        self.assertEqual(graphs[0, 0, 1], 1)
        self.assertEqual(graphs[0, 1, 0], 0)
        self.assertEqual(graphs[1, 1, 0], 1)
        self.assertEqual(graphs[1, 0, 1], 0)
        self.assertFalse(np.array_equal(graphs[0], graphs[0].T))
        self.assertFalse(np.array_equal(graphs[1], graphs[1].T))
        self.assertFalse(np.array_equal(graphs[0], graphs[1]))

    def test_three_station_directed_toy(self) -> None:
        # A is north of B; only A -> B is active, while C -> B is inactive.
        adjacency = torch.zeros((3, 3), dtype=torch.int8)
        adjacency[0, 1] = 1
        edge_index = adjacency_to_edge_index(adjacency)
        self.assertTrue(torch.equal(edge_index, torch.tensor([[0], [1]])))

    def test_batched_offsets_keep_graphs_disjoint(self) -> None:
        adjacency = torch.zeros((2, 3, 3, 3), dtype=torch.int8)
        adjacency[0, 0, 0, 1] = 1
        adjacency[0, 1, 2, 1] = 1
        adjacency[1, 0, 1, 2] = 1
        edge_index = batched_adjacency_to_edge_index(adjacency)
        expected = torch.tensor([[0, 5, 10], [1, 4, 11]])
        self.assertTrue(torch.equal(edge_index, expected))
        self.assertLess(int(edge_index[:, :2].max()), 6)
        self.assertGreaterEqual(int(edge_index[:, 2:].min()), 6)

    def test_empty_batch_has_correct_shape(self) -> None:
        adjacency = torch.zeros((2, 24, 5, 5), dtype=torch.int8)
        edge_index = batched_adjacency_to_edge_index(adjacency)
        self.assertEqual(tuple(edge_index.shape), (2, 0))


if __name__ == "__main__":
    unittest.main()