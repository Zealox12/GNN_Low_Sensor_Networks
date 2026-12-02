import unittest

import torch
import torch.nn.functional as F

from src.engine.graph_builder import batched_adjacency_to_edge_index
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

    def test_dynamic_binary_path_matches_legacy_gat_calls_with_fixed_seed(self) -> None:
        torch.manual_seed(19)
        x = torch.randn(1, 2, 3, 7)
        adjacency = torch.eye(3, dtype=torch.int8).expand(1, 2, 3, 3).contiguous()
        adjacency[:, :, 0, 1] = 1
        model = SpatialGAT(in_features=7, hidden_channels=4, out_channels=3, heads=2)
        model.eval()

        actual = model(x, adjacency)
        edge_index = batched_adjacency_to_edge_index(adjacency)
        flat_x = x.reshape(1 * 2 * 3, -1)
        hidden = F.elu(model.intermediate(flat_x, edge_index))
        hidden = F.dropout(hidden, p=model.dropout, training=False)
        expected = model.final(hidden, edge_index).reshape(1, 2, 3, 3)

        self.assertTrue(torch.equal(actual, expected))
        self.assertFalse(model.use_edge_weights)
        self.assertIsNone(model.intermediate.edge_dim)

    def test_static_path_passes_float_adjacency_as_edge_attributes(self) -> None:
        torch.manual_seed(23)
        x = torch.randn(1, 2, 3, 7)
        adjacency = torch.full((1, 2, 3, 3), 0.35, dtype=torch.float32)
        adjacency.diagonal(dim1=-2, dim2=-1).fill_(1.0)
        captured: list[torch.Tensor | None] = []
        model = SpatialGAT(
            in_features=7,
            hidden_channels=4,
            out_channels=3,
            heads=2,
            use_edge_weights=True,
        )
        model.eval()
        with torch.no_grad():
            for conv in (model.intermediate, model.final):
                conv.att_src.zero_()
                conv.att_dst.zero_()
        handle = model.intermediate.register_forward_pre_hook(
            lambda _module, _args, kwargs: captured.append(kwargs.get("edge_attr")),
            with_kwargs=True,
        )
        try:
            output = model(x, adjacency)
        finally:
            handle.remove()

        self.assertEqual(tuple(output.shape), (1, 2, 3, 3))
        self.assertEqual(len(captured), 1)
        self.assertIsNotNone(captured[0])
        self.assertTrue(torch.any(captured[0] == 0.35))

        stronger_edges = adjacency.clone()
        stronger_edges[~torch.eye(3, dtype=torch.bool).expand_as(stronger_edges)] = 0.7
        stronger_output = model(x, stronger_edges)
        self.assertFalse(torch.equal(output, stronger_output))


if __name__ == "__main__":
    unittest.main()