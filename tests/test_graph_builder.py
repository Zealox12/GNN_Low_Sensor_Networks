import unittest

import torch

from src.engine.graph_builder import (
    adjacency_to_edge_index,
    batched_adjacency_to_edge_index,
)


class GraphBuilderTests(unittest.TestCase):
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