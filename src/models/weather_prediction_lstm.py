import torch
import torch.nn as nn


class WeatherPredictionLSTM(nn.Module):
    """Autoregressively predict future temperature and humidity from history."""

    def __init__(self, input_channels: int = 2, hidden_channels: int = 32, horizon: int = 24) -> None:
        super().__init__()
        self.horizon = horizon
        self.encoder = nn.LSTM(input_channels, hidden_channels, batch_first=True)
        self.decoder = nn.LSTM(input_channels, hidden_channels, batch_first=True)
        self.output = nn.Linear(hidden_channels, input_channels)

    def forward(self, historical_weather: torch.Tensor) -> torch.Tensor:
        assert historical_weather.ndim == 4, historical_weather.shape
        batch_size, history_steps, num_nodes, channels = historical_weather.shape
        assert channels == 2, historical_weather.shape

        node_sequences = historical_weather.permute(0, 2, 1, 3).reshape(
            batch_size * num_nodes, history_steps, channels
        )
        _, state = self.encoder(node_sequences)
        previous = node_sequences[:, -1:, :]
        predictions: list[torch.Tensor] = []
        for _ in range(self.horizon):
            decoded, state = self.decoder(previous, state)
            previous = self.output(decoded)
            predictions.append(previous[:, 0, :])

        result = torch.stack(predictions, dim=1).reshape(
            batch_size, num_nodes, self.horizon, channels
        ).permute(0, 2, 1, 3)
        assert result.shape == (batch_size, self.horizon, num_nodes, channels)
        return result
