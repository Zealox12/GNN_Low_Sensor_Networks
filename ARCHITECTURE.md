# Architecture Overview (Concise)

**Goal:** Wind-gated Spatio-Temporal GNN for AQI forecasting on sparse sensor networks.

**Main components**
- Spatial module: GAT layers with dynamic `edge_attr` built from wind azimuth (Wang et al.).
- Temporal encoder: Bi-LSTM over per-node spatial embeddings (lookback=24).
- Decoder: GRU that produces a fixed-size node embedding for fusion.
- Fusion: Concatenate GRU output with provided Open-Meteo forecast tensor and pass through FC to predict AQI.

Mermaid diagram:

```mermaid
graph LR
  X_seq[Input: X_seq (batch, seq, N, F)] --> Spatial[Spatial GAT (per t) w/ wind gates]
  Spatial --> Temporal[Bi-LSTM Encoder]
  Temporal --> Decoder[GRU Decoder]
  Meteo[Meteo Forecast (batch, N, M)] --> Fusion[Concat + FC]
  Decoder --> Fusion --> Y[Prediction (batch, N, H)]
```

Key tensor shapes

- `node_coords`: [N, 2] (lat, lon radians)
- `wind_dir_seq`: [batch, seq] or [batch, seq, N] (degrees)
- `x_seq`: [batch, seq, N, in_features]
- `meteo_forecast`: [batch, N, meteo_dim]
- `y_pred`: [batch, N, prediction_horizon * out_features]

Running flow (summary)

1. DataLoader provides `x_seq`, `node_coords`, `wind_dir_seq`, `meteo_forecast`, `y_true`.
2. For each time t in lookback: construct directed `edge_index` and `edge_attr` using azimuth vs wind angle.
3. Apply GATConv with `edge_attr` to get spatial embeddings per node.
4. Stack spatial embeddings across seq -> Bi-LSTM encoder -> GRU decoder.
5. Concatenate decoder output with `meteo_forecast` and FC to produce per-node forecast.

UQ: MC-dropout inference is implemented in `src/engine/uq.py`.
