import unittest

import torch

from src.engine.losses import MaskedHuberLoss
from src.models.wind_gated_stgnn import WindGatedSTGNN, count_parameters


class WindGatedSTGNNTests(unittest.TestCase):
	def test_offline_source_rows_are_removed_and_self_loops_kept(self) -> None:
		x = torch.randn(1, 1, 3, 3)
		adjacency = torch.zeros(1, 1, 3, 3)
		adjacency[0, 0, 0, 1] = 1
		adjacency[0, 0, 1, 0] = 1
		future_meteo = torch.randn(1, 1, 3, 2)
		m_hist = torch.tensor([[[0.0, 1.0, 1.0]]])
		model = WindGatedSTGNN(
			in_features=3,
			gat_hidden=2,
			gat_out=2,
			gat_heads=1,
			lstm_hidden=2,
			gru_hidden=2,
			prediction_horizon=1,
			num_nodes=3,
			mask_offline_sources=True,
		)
		masked_adjacencies = []
		hook = model.spatial.register_forward_pre_hook(
			lambda _module, inputs: masked_adjacencies.append(inputs[1].clone())
		)
		try:
			with torch.no_grad():
				model(x, adjacency, future_meteo, m_hist=m_hist)
		finally:
			hook.remove()

		masked = masked_adjacencies[0][0, 0]
		self.assertEqual(float(masked[0, 1]), 0.0)
		self.assertEqual(float(masked[1, 0]), 1.0)
		self.assertTrue(torch.equal(torch.diagonal(masked), torch.ones(3)))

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

	def test_custom_feature_weather_horizon_and_node_dimensions(self) -> None:
		batch_size, input_steps, num_nodes = 1, 7, 4
		horizon, in_features, meteo_dim = 2, 9, 3
		x = torch.randn(batch_size, input_steps, num_nodes, in_features)
		adjacency = torch.eye(num_nodes).expand(
			batch_size, input_steps, num_nodes, num_nodes
		).contiguous()
		future_meteo = torch.randn(batch_size, horizon, num_nodes, meteo_dim)
		model = WindGatedSTGNN(
			in_features=in_features,
			meteo_dim=meteo_dim,
			prediction_horizon=horizon,
			num_nodes=num_nodes,
			gat_hidden=2,
			gat_out=2,
			gat_heads=1,
			lstm_hidden=2,
			gru_hidden=2,
		)
		with torch.no_grad():
			prediction = model(x, adjacency, future_meteo)
		self.assertEqual(tuple(prediction.shape), (batch_size, horizon, num_nodes))

	def test_graph_mode_none_uses_identity_adjacency(self) -> None:
		batch_size, input_steps, num_nodes = 1, 2, 3
		x = torch.randn(batch_size, input_steps, num_nodes, 3)
		adjacency = torch.ones(batch_size, input_steps, num_nodes, num_nodes)
		future_meteo = torch.randn(batch_size, 1, num_nodes, 2)
		model = WindGatedSTGNN(
			in_features=3,
			gat_hidden=2,
			gat_out=2,
			gat_heads=1,
			lstm_hidden=2,
			gru_hidden=2,
			prediction_horizon=1,
			num_nodes=num_nodes,
			graph_mode="none",
		)
		debug_capture = {}
		with torch.no_grad():
			model(x, adjacency, future_meteo, debug_capture=debug_capture)
		expected = torch.eye(num_nodes).view(1, 1, num_nodes, num_nodes).expand(
			batch_size, input_steps, num_nodes, num_nodes
		)
		self.assertTrue(torch.equal(debug_capture["adj"], expected))

	def test_split_clocks_requires_positive_clock_channels(self) -> None:
		with self.assertRaisesRegex(ValueError, "num_clock_channels >= 1"):
			WindGatedSTGNN(
				in_features=8,
				split_clocks=True,
				num_clock_channels=0,
			)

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