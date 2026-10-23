import torch
import torch.nn as nn


class ForecastFusionHead(nn.Module):
    """Fuse decoder state, attention context, and target-hour weather."""

    def __init__(
        self,
        decoder_channels: int,
        context_channels: int,
        meteo_channels: int = 2,
        meteo_embedding: int = 8,
        hidden_channels: int = 64,
        dropout: float = 0.1,
        use_future_meteo: bool = True,
    ) -> None:
        super().__init__()
        self.use_future_meteo = use_future_meteo
        self.meteo_projection = nn.Linear(meteo_channels, meteo_embedding) if use_future_meteo else None
        fusion_channels = decoder_channels + context_channels
        if use_future_meteo:
            fusion_channels += meteo_embedding
        self.predictor = nn.Sequential(
            nn.Linear(fusion_channels, hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )

    def forward(
        self,
        decoder_features: torch.Tensor,
        context_features: torch.Tensor,
        future_meteo: torch.Tensor,
    ) -> torch.Tensor:
        assert decoder_features.ndim == context_features.ndim == future_meteo.ndim == 4
        batch_size, horizon, num_nodes, _ = decoder_features.shape
        assert context_features.shape[:3] == (batch_size, horizon, num_nodes)
        assert future_meteo.shape[:3] == (batch_size, horizon, num_nodes)
        features = [decoder_features, context_features]
        if self.use_future_meteo:
            assert self.meteo_projection is not None
            features.append(self.meteo_projection(future_meteo))
        fused = torch.cat(features, dim=-1)
        prediction = self.predictor(fused).squeeze(-1)  # (B, T_out, N)
        assert prediction.shape == (batch_size, horizon, num_nodes)
        return prediction