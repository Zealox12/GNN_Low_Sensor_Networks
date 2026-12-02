
import math
from typing import Any

import torch
import torch.nn as nn

from src.models.fusion import ForecastFusionHead
from src.models.spatial_gat import SpatialGAT
from src.models.temporal_seq2seq import TemporalSeq2Seq
from src.models.weather_prediction_lstm import WeatherPredictionLSTM


class WindGatedSTGNN(nn.Module):
	"""Forecast PM2.5 from history and per-hour wind graphs."""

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
		use_edge_weights: bool = False,
		graph_mode: str = "dynamic",
		mask_offline_sources: bool = False,
		split_clocks: bool = False,
		num_clock_channels: int = 4,
		residual_head: bool = False,
		in_channels: int | None = None,
		num_nodes: int | None = None,
		out_steps: int | None = None,
	) -> None:
		super().__init__()
		in_features = in_channels if in_channels is not None else in_features
		prediction_horizon = out_steps if out_steps is not None else prediction_horizon
		if in_features < 1:
			raise ValueError(f"input features must be positive, got {in_features}")
		if meteo_dim < 1:
			raise ValueError(f"future weather channels must be positive, got {meteo_dim}")
		if prediction_horizon < 1:
			raise ValueError(f"prediction horizon must be positive, got {prediction_horizon}")
		if graph_mode not in {"dynamic", "static", "none"}:
			raise ValueError(f"unsupported graph mode {graph_mode!r}")
		if num_clock_channels < 0:
			raise ValueError("num_clock_channels must be non-negative")
		if split_clocks and num_clock_channels < 1:
			raise ValueError("split_clocks requires num_clock_channels >= 1")

		self.in_features = in_features
		self.meteo_dim = meteo_dim
		self.num_nodes = num_nodes
		self.out_steps = prediction_horizon
		self.use_graph = use_graph
		self.use_weather_lstm = use_weather_lstm
		self.graph_mode = graph_mode
		self.mask_offline_sources = mask_offline_sources
		self.split_clocks = split_clocks
		self.clock_channels_arg = num_clock_channels
		self.num_clock_channels = num_clock_channels if split_clocks else 0
		gat_in_dim = in_features - self.num_clock_channels
		assert gat_in_dim > 0
		self.residual_head = residual_head
		if not math.isfinite(weather_loss_weight) or weather_loss_weight < 0:
			raise ValueError("weather_loss_weight must be finite and non-negative")
		self.weather_loss_weight = weather_loss_weight
		self.weather_predictor = (
			WeatherPredictionLSTM(input_channels=meteo_dim, horizon=prediction_horizon)
			if use_weather_lstm else None
		)
		self.spatial = SpatialGAT(
			in_features=gat_in_dim,
			hidden_channels=gat_hidden,
			out_channels=gat_out,
			heads=gat_heads,
			dropout=dropout,
			use_edge_weights=use_edge_weights,
		) if use_graph else None
		self.temporal = TemporalSeq2Seq(
			input_channels=(
				gat_out + self.num_clock_channels
				if use_graph
				else in_features
			),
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

	@classmethod
	def from_config(cls, cfg: dict[str, Any]) -> "WindGatedSTGNN":
		config = dict(cfg)
		config.update(
			use_edge_weights=cfg.get("use_edge_weights", False),
			graph_mode=cfg.get("graph_mode", "dynamic"),
			mask_offline_sources=cfg.get("mask_offline_sources", False),
			split_clocks=cfg.get("split_clocks", False),
			num_clock_channels=cfg.get("num_clock_channels", 4),
			residual_head=cfg.get("residual_head", False),
			in_channels=cfg.get("in_channels", None),
			num_nodes=cfg.get("num_nodes", None),
			out_steps=cfg.get("out_steps", None),
		)
		return cls(**config)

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
		m_hist: torch.Tensor | None = None,
		static_adj: torch.Tensor | None = None,
		persistence_anchor: torch.Tensor | None = None,
		debug_capture: dict[str, torch.Tensor] | None = None,
	) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]] | tuple[torch.Tensor, torch.Tensor]:
		assert x_history.ndim == 4, (
			f"expected X=(B,T,N,{self.in_features}), got {tuple(x_history.shape)}"
		)
		batch_size, input_steps, num_nodes, features = x_history.shape
		assert features == self.in_features, x_history.shape
		if self.num_nodes is not None:
			assert num_nodes == self.num_nodes, x_history.shape
		if future_meteo is not None:
			assert future_meteo.shape == (
				batch_size, self.out_steps, num_nodes, self.meteo_dim
			), future_meteo.shape
		if not self.use_weather_lstm:
			assert future_meteo is not None, "oracle future weather is required when use_weather_lstm=False"
		if y_target is not None:
			assert y_target.shape == (batch_size, self.out_steps, num_nodes), y_target.shape
			assert y_mask is not None and y_mask.shape == y_target.shape
		else:
			assert y_mask is None, "y_mask cannot be supplied without y_target"
			assert teacher_forcing_ratio == 0.0

		eye = torch.eye(num_nodes, device=x_history.device).view(
			1, 1, num_nodes, num_nodes
		)
		if self.graph_mode == "none":
			graph_adjacency = eye.clone().expand(
				batch_size, input_steps, num_nodes, num_nodes
			)
		elif self.graph_mode == "static":
			assert static_adj is not None
			graph_adjacency = static_adj.float()
			if graph_adjacency.ndim == 2:
				graph_adjacency = graph_adjacency.view(
					1, 1, num_nodes, num_nodes
				).expand(batch_size, input_steps, num_nodes, num_nodes)
		else:
			assert adjacency.shape == (
				batch_size, input_steps, num_nodes, num_nodes
			), adjacency.shape
			graph_adjacency = adjacency.float()

		if self.mask_offline_sources and self.graph_mode != "none":
			assert m_hist is not None
			graph_adjacency = graph_adjacency * m_hist.float().unsqueeze(-1)
			graph_adjacency = graph_adjacency * (1.0 - eye) + eye

		if self.split_clocks:
			x_phys = x_history[..., :-self.num_clock_channels]
			x_clocks = x_history[..., -self.num_clock_channels:]
		else:
			x_phys = x_history
			x_clocks = None

		if self.use_graph:
			assert self.spatial is not None
			if return_attention:
				spatial_features, attention = self.spatial(
					x_phys, graph_adjacency, return_attention_weights=True
				)
			else:
				spatial_features = self.spatial(x_phys, graph_adjacency)
			temporal_in = (
				torch.cat((spatial_features, x_clocks), dim=-1)
				if x_clocks is not None
				else spatial_features
			)
		else:
			assert not return_attention, "attention weights are unavailable when use_graph=False"
			temporal_in = x_history

		if debug_capture is not None:
			debug_capture["adj"] = graph_adjacency.detach()
			debug_capture["x_phys"] = x_phys.detach()
			debug_capture["temporal_in"] = temporal_in.detach()

		# The last observed standardized PM2.5 starts the autoregressive decoder.
		last_pm25 = x_history[:, -1, :, 0]  # (B, N)
		predicted_weather = None
		if self.weather_predictor is not None:
			predicted_weather = self.weather_predictor(x_history[..., 1:3])
		decoder_features, context_features = self.temporal(
			temporal_in,
			last_pm25,
			teacher_targets=y_target,
			teacher_mask=y_mask,
			teacher_forcing_ratio=teacher_forcing_ratio,
			decoder_weather=predicted_weather,
		)
		fusion_weather = predicted_weather if predicted_weather is not None else future_meteo
		assert fusion_weather is not None
		prediction = self.fusion(decoder_features, context_features, fusion_weather)
		assert prediction.shape == (batch_size, self.out_steps, num_nodes), prediction.shape
		if self.residual_head:
			assert persistence_anchor is not None
			prediction = persistence_anchor + prediction
		if return_weather_prediction:
			assert predicted_weather is not None, "weather predictions require use_weather_lstm=True"
			return prediction, predicted_weather
		if return_attention:
			return prediction, attention
		return prediction


def count_parameters(model: nn.Module) -> int:
	return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
