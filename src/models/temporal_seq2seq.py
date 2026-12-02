import torch
import torch.nn as nn


class TemporalSeq2Seq(nn.Module):
    """Encode each station's history and decode T_in input steps with additive attention."""

    def __init__(
        self,
        input_channels: int,
        lstm_hidden: int = 32,
        gru_hidden: int = 64,
        horizon: int = 24,
        attention_channels: int = 32,
        use_attention: bool = True,
        decoder_weather_channels: int = 0,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.use_attention = use_attention
        self.encoder = nn.LSTM(
            input_channels,
            lstm_hidden,
            batch_first=True,
            bidirectional=True,
        )
        encoder_channels = 2 * lstm_hidden
        self.initial_state = nn.Linear(encoder_channels, gru_hidden)
        self.encoder_attention = nn.Linear(encoder_channels, attention_channels, bias=False)
        self.decoder_attention = nn.Linear(gru_hidden, attention_channels, bias=False)
        self.attention_score = nn.Linear(attention_channels, 1, bias=False)
        self.decoder_input = nn.Linear(
            encoder_channels + 1 + decoder_weather_channels, gru_hidden
        )
        self.decoder_weather_channels = decoder_weather_channels
        self.decoder = nn.GRU(gru_hidden, gru_hidden, batch_first=True)
        self.feedback = nn.Linear(gru_hidden, 1)
        self.encoder_channels = encoder_channels
        self.gru_hidden = gru_hidden

    def forward(
        self,
        spatial_features: torch.Tensor,
        last_pm25: torch.Tensor,
        teacher_targets: torch.Tensor | None = None,
        teacher_mask: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.0,
        decoder_weather: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert spatial_features.ndim == 4, spatial_features.shape
        batch_size, input_steps, num_nodes, input_channels = spatial_features.shape
        assert input_steps >= 1, f"expected at least one input step, got {input_steps}"
        assert last_pm25.shape == (batch_size, num_nodes), last_pm25.shape
        assert 0.0 <= teacher_forcing_ratio <= 1.0, teacher_forcing_ratio
        if teacher_targets is not None:
            assert teacher_targets.shape == (batch_size, self.horizon, num_nodes)
            assert teacher_mask is not None and teacher_mask.shape == teacher_targets.shape
        else:
            assert teacher_forcing_ratio == 0.0, "teacher targets required when forcing is enabled"
        if self.decoder_weather_channels:
            assert decoder_weather is not None
            assert decoder_weather.shape == (
                batch_size, self.horizon, num_nodes, self.decoder_weather_channels
            ), decoder_weather.shape
        else:
            assert decoder_weather is None

        # Treat stations as the recurrent batch: (B*N, T_in, d_gat).
        station_sequence = spatial_features.permute(0, 2, 1, 3).reshape(
            batch_size * num_nodes, input_steps, input_channels
        )
        encoder_out, (hidden, _) = self.encoder(station_sequence)
        encoder_out = encoder_out.reshape(batch_size, num_nodes, input_steps, self.encoder_channels)
        # (B*N, T_in, 2*d_lstm), the final state joins both LSTM directions.
        encoder_flat = encoder_out.reshape(batch_size * num_nodes, input_steps, self.encoder_channels)
        initial = torch.cat((hidden[0], hidden[1]), dim=-1)
        decoder_state = torch.tanh(self.initial_state(initial)).unsqueeze(0)  # (1, B*N, d_gru)
        projected_encoder = self.encoder_attention(encoder_flat)
        previous_value = last_pm25.reshape(batch_size * num_nodes, 1)
        decoded_steps: list[torch.Tensor] = []
        contexts: list[torch.Tensor] = []
        clean_targets = torch.nan_to_num(teacher_targets) if teacher_targets is not None else None

        for step in range(self.horizon):
            if self.use_attention:
                query = self.decoder_attention(decoder_state[-1]).unsqueeze(1)
                attention_logits = self.attention_score(
                    torch.tanh(projected_encoder + query)
                ).squeeze(-1)
                attention_weights = torch.softmax(attention_logits, dim=-1)  # (B*N, T_in)
                context = torch.sum(attention_weights.unsqueeze(-1) * encoder_flat, dim=1)
            else:
                context = encoder_flat.mean(dim=1)
            decoder_values = [previous_value, context]
            if decoder_weather is not None:
                decoder_values.append(
                    decoder_weather[:, step].reshape(
                        batch_size * num_nodes, self.decoder_weather_channels
                    )
                )
            decoder_input = torch.tanh(
                self.decoder_input(torch.cat(decoder_values, dim=-1))
            )
            decoder_out, decoder_state = self.decoder(decoder_input.unsqueeze(1), decoder_state)
            state = decoder_out[:, 0, :]
            decoded_steps.append(state)
            contexts.append(context)
            previous_value = self.feedback(state)

            if step + 1 < self.horizon and clean_targets is not None and teacher_forcing_ratio > 0:
                target_step = clean_targets[:, step, :].reshape(batch_size * num_nodes, 1)
                observed_step = teacher_mask[:, step, :].reshape(batch_size * num_nodes, 1).bool()
                use_teacher = torch.rand_like(previous_value) < teacher_forcing_ratio
                use_teacher = use_teacher & observed_step
                previous_value = torch.where(use_teacher, target_step, previous_value)

        decoder_features = torch.stack(decoded_steps, dim=1).reshape(
            batch_size, num_nodes, self.horizon, self.gru_hidden
        ).permute(0, 2, 1, 3)
        context_features = torch.stack(contexts, dim=1).reshape(
            batch_size, num_nodes, self.horizon, self.encoder_channels
        ).permute(0, 2, 1, 3)
        assert decoder_features.shape == (batch_size, self.horizon, num_nodes, self.gru_hidden)
        assert context_features.shape == (batch_size, self.horizon, num_nodes, self.encoder_channels)
        return decoder_features, context_features