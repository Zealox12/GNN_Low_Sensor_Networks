
import torch
import torch.nn as nn

from src.models.fusion import ForecastFusionHead
from src.models.spatial_gat import SpatialGAT
from src.models.temporal_seq2seq import TemporalSeq2Seq


class WindGatedSTGNN(nn.Module):
	"""Forecast 24 PM2.5 hours from history and per-hour wind graphs."""

	def __init__(
		self,
		in_features: int = 7,
		gat_hidden: int = 16,
		gat_out: int = 16,
		gat_heads: int = 2,
		lstm_hidden: int = 32,
		gru_hidden: int = 64,
		meteo_dim: int = 2,
		prediction_horizon: int = 24,
		dropout: float = 0.1,
		use_graph: bool = True,
		use_attention: bool = True,
		use_future_meteo: bool = True,
	) -> None:
		super().__init__()
		if in_features != 7:
			raise ValueError(f"T0 data has 7 input features, got {in_features}")
		if meteo_dim != 2:
			raise ValueError(f"future weather has 2 features, got {meteo_dim}")
		if prediction_horizon != 24:
			raise ValueError(f"the handoff target horizon is 24, got {prediction_horizon}")

		self.use_graph = use_graph
		self.spatial = SpatialGAT(
			in_features=in_features,
			hidden_channels=gat_hidden,
			out_channels=gat_out,
			heads=gat_heads,
			dropout=dropout,
		) if use_graph else None
		self.temporal = TemporalSeq2Seq(
			input_channels=gat_out if use_graph else in_features,
			lstm_hidden=lstm_hidden,
			gru_hidden=gru_hidden,
			horizon=prediction_horizon,
			use_attention=use_attention,
		)
		self.fusion = ForecastFusionHead(
			decoder_channels=gru_hidden,
			context_channels=2 * lstm_hidden,
			meteo_channels=meteo_dim,
			dropout=dropout,
			use_future_meteo=use_future_meteo,
		)

	def forward(
		self,
		x_history: torch.Tensor,
		adjacency: torch.Tensor,
		future_meteo: torch.Tensor,
		y_target: torch.Tensor | None = None,
		y_mask: torch.Tensor | None = None,
		teacher_forcing_ratio: float = 0.0,
		return_attention: bool = False,
	) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
		assert x_history.ndim == 4, f"expected X=(B,24,N,7), got {tuple(x_history.shape)}"
		batch_size, input_steps, num_nodes, features = x_history.shape
		assert input_steps == 24 and features == 7, x_history.shape
		assert adjacency.shape == (batch_size, 24, num_nodes, num_nodes), adjacency.shape
		assert future_meteo.shape == (batch_size, 24, num_nodes, 2), future_meteo.shape
		if y_target is not None:
			assert y_target.shape == (batch_size, 24, num_nodes), y_target.shape
			assert y_mask is not None and y_mask.shape == y_target.shape
		else:
			assert y_mask is None, "y_mask cannot be supplied without y_target"
			assert teacher_forcing_ratio == 0.0

		if self.use_graph:
			assert self.spatial is not None
			if return_attention:
				spatial_features, attention = self.spatial(
					x_history, adjacency, return_attention_weights=True
				)
			else:
				spatial_features = self.spatial(x_history, adjacency)
		else:
			assert not return_attention, "attention weights are unavailable when use_graph=False"
			spatial_features = x_history

		# The last observed standardized PM2.5 starts the autoregressive decoder.
		last_pm25 = x_history[:, -1, :, 0]  # (B, N)
		decoder_features, context_features = self.temporal(
			spatial_features,
			last_pm25,
			teacher_targets=y_target,
			teacher_mask=y_mask,
			teacher_forcing_ratio=teacher_forcing_ratio,
		)
		prediction = self.fusion(decoder_features, context_features, future_meteo)
		assert prediction.shape == (batch_size, 24, num_nodes), prediction.shape
		if return_attention:
			return prediction, attention
		return prediction


def count_parameters(model: nn.Module) -> int:
	return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
