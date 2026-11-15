
import math

import torch
import torch.nn as nn

from src.models.fusion import ForecastFusionHead
from src.models.spatial_gat import SpatialGAT
from src.models.temporal_seq2seq import TemporalSeq2Seq
from src.models.weather_prediction_lstm import WeatherPredictionLSTM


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
		use_weather_lstm: bool = False,
		weather_loss_weight: float = 1.0,
	) -> None:
		super().__init__()
		if in_features not in {7, 11}:
			raise ValueError(f"input features must be 7 or 11, got {in_features}")
		if meteo_dim != 2:
			raise ValueError(f"future weather has 2 features, got {meteo_dim}")
		if prediction_horizon != 24:
			raise ValueError(f"the handoff target horizon is 24, got {prediction_horizon}")

		self.in_features = in_features
		self.use_graph = use_graph
		self.use_weather_lstm = use_weather_lstm
		if not math.isfinite(weather_loss_weight) or weather_loss_weight < 0:
			raise ValueError("weather_loss_weight must be finite and non-negative")
		self.weather_loss_weight = weather_loss_weight
		self.weather_predictor = (
			WeatherPredictionLSTM(input_channels=meteo_dim, horizon=prediction_horizon)
			if use_weather_lstm else None
		)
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
			decoder_weather_channels=meteo_dim if use_weather_lstm else 0,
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
		future_meteo: torch.Tensor | None,
		y_target: torch.Tensor | None = None,
		y_mask: torch.Tensor | None = None,
		teacher_forcing_ratio: float = 0.0,
		return_attention: bool = False,
		return_weather_prediction: bool = False,
	) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]] | tuple[torch.Tensor, torch.Tensor]:
		assert x_history.ndim == 4, (
			f"expected X=(B,24,N,{self.in_features}), got {tuple(x_history.shape)}"
		)
		batch_size, input_steps, num_nodes, features = x_history.shape
		assert input_steps == 24 and features == self.in_features, x_history.shape
		assert adjacency.shape == (batch_size, 24, num_nodes, num_nodes), adjacency.shape
		if future_meteo is not None:
			assert future_meteo.shape == (batch_size, 24, num_nodes, 2), future_meteo.shape
		if not self.use_weather_lstm:
			assert future_meteo is not None, "oracle future weather is required when use_weather_lstm=False"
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
		predicted_weather = None
		if self.weather_predictor is not None:
			predicted_weather = self.weather_predictor(x_history[..., 1:3])
		decoder_features, context_features = self.temporal(
			spatial_features,
			last_pm25,
			teacher_targets=y_target,
			teacher_mask=y_mask,
			teacher_forcing_ratio=teacher_forcing_ratio,
			decoder_weather=predicted_weather,
		)
		fusion_weather = predicted_weather if predicted_weather is not None else future_meteo
		assert fusion_weather is not None
		prediction = self.fusion(decoder_features, context_features, fusion_weather)
		assert prediction.shape == (batch_size, 24, num_nodes), prediction.shape
		if return_weather_prediction:
			assert predicted_weather is not None, "weather predictions require use_weather_lstm=True"
			return prediction, predicted_weather
		if return_attention:
			return prediction, attention
		return prediction


def count_parameters(model: nn.Module) -> int:
	return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
