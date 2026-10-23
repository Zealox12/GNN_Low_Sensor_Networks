import unittest

import torch

from src.models.spatial_gat import SpatialGAT


class SpatialGATTests(unittest.TestCase):
    def test_output_shape_and_target_attention_normalization(self) -> None:
        torch.manual_seed(7)
        batch_size, time_steps, num_nodes = 2, 3, 5
        x = torch.randn(batch_size, time_steps, num_nodes, 7)
        adjacency = torch.zeros(batch_size, time_steps, num_nodes, num_nodes, dtype=torch.int8)
        adjacency[..., 0, 1] = 1
        adjacency[..., 2, 1] = 1
        adjacency[..., 3, 4] = 1

        model = SpatialGAT(in_features=7, hidden_channels=4, out_channels=6, heads=2)
        model.eval()
        output, (edge_index, alpha) = model(x, adjacency, return_attention_weights=True)

        self.assertEqual(tuple(output.shape), (batch_size, time_steps, num_nodes, 6))
        self.assertEqual(alpha.shape[0], edge_index.shape[1])
        target_sums = torch.zeros((batch_size * time_steps * num_nodes, alpha.shape[1]))
        target_sums.index_add_(0, edge_index[1], alpha)
        active_nodes = torch.unique(edge_index[1])
        self.assertTrue(torch.allclose(target_sums[active_nodes], torch.ones_like(target_sums[active_nodes]), atol=1e-6))


if __name__ == "__main__":
    unittest.main()