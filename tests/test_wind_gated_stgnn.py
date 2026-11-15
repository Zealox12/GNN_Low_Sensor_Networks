import unittest

import torch

from src.engine.losses import MaskedHuberLoss
from src.models.wind_gated_stgnn import WindGatedSTGNN, count_parameters


class WindGatedSTGNNTests(unittest.TestCase):
	def test_eleven_feature_input_is_supported(self) -> None:
		batch_size, num_nodes = 1, 5
		x = torch.randn(batch_size, 24, num_nodes, 11)
		adjacency = torch.eye(num_nodes, dtype=torch.int8).expand(
			batch_size, 24, num_nodes, num_nodes
		).contiguous()
		future_meteo = torch.randn(batch_size, 24, num_nodes, 2)
		model = WindGatedSTGNN(in_features=11, gat_hidden=8, gat_out=8)
		with torch.no_grad():
			prediction = model(x, adjacency, future_meteo)
		self.assertEqual(tuple(prediction.shape), (batch_size, 24, num_nodes))

	def test_forward_backward_on_dummy_batch(self) -> None:
		torch.manual_seed(23)
		batch_size, num_nodes = 2, 5
		x = torch.randn(batch_size, 24, num_nodes, 7)
		adjacency = torch.zeros(batch_size, 24, num_nodes, num_nodes, dtype=torch.int8)
		adjacency[..., 0, 1] = 1
		adjacency[..., 2, 1] = 1
		future_meteo = torch.randn(batch_size, 24, num_nodes, 2)
		target = torch.randn(batch_size, 24, num_nodes)
		target[0, 0, 0] = float("nan")
		mask = torch.isfinite(target).float()

		model = WindGatedSTGNN(gat_hidden=8, gat_out=8, lstm_hidden=8, gru_hidden=12)
		prediction = model(x, adjacency, future_meteo)
		self.assertEqual(tuple(prediction.shape), (batch_size, 24, num_nodes))
		loss = MaskedHuberLoss()(prediction, target, mask)
		loss.backward()
		self.assertTrue(torch.isfinite(loss))
		self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
		self.assertGreater(count_parameters(model), 0)


if __name__ == "__main__":
	unittest.main()