import unittest

import numpy as np
import torch

from scripts.build_variants import reconstruct_wind_graphs
from src.engine.graph_builder import (
    adjacency_to_edge_index,
    batched_adjacency_to_edge_index,
    batched_weighted_adjacency_to_edge_index,
    static_distance_adjacency,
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

    def test_static_distance_graph_is_gaussian_symmetric_and_float32(self) -> None:
        coordinates = np.array(
            [[24.9, 67.0], [24.91, 67.0], [24.92, 67.01]], dtype=np.float64
        )
        adjacency = static_distance_adjacency(coordinates)

        self.assertEqual(adjacency.dtype, np.float32)
        self.assertTrue(np.allclose(adjacency, adjacency.T))
        self.assertTrue(np.array_equal(np.diag(adjacency), np.ones(3)))
        self.assertTrue(np.all((adjacency > 0) & (adjacency <= 1)))

    def test_weighted_edges_preserve_continuous_adjacency_values(self) -> None:
        adjacency = torch.tensor(
            [[[[1.0, 0.4], [0.2, 1.0]]]], dtype=torch.float32
        )
        edge_index, edge_attr = batched_weighted_adjacency_to_edge_index(adjacency)

        self.assertTrue(
            torch.equal(edge_index, torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1]]))
        )
        self.assertTrue(
            torch.equal(edge_attr.squeeze(-1), torch.tensor([1.0, 0.4, 0.2, 1.0]))
        )

    def test_weighted_edges_drop_zero_weight_entries(self) -> None:
        adjacency = torch.tensor(
            [[[[1.0, 0.0], [0.25, 1.0]]]], dtype=torch.float32
        )
        edge_index, edge_attr = batched_weighted_adjacency_to_edge_index(adjacency)

        self.assertTrue(
            torch.equal(edge_index, torch.tensor([[0, 1, 1], [0, 0, 1]]))
        )
        self.assertTrue(
            torch.equal(edge_attr.squeeze(-1), torch.tensor([1.0, 0.25, 1.0]))
        )


if __name__ == "__main__":
    unittest.main()