# How The Wind-Aware GNN Is Built

This guide explains, step by step, how the project represents five air-quality stations as a graph and how the neural network uses that graph to make a 24-hour PM2.5 forecast. It follows the current implementation in `src/models/` and `src/engine/`.

For a detailed formula-and-shape walkthrough of all seven steps, see [MODEL_STEPS_1_TO_7.md](MODEL_STEPS_1_TO_7.md).
For a simple slide-ready diagram of the training workflow and hyperparameters, see [TRAINING_METHODOLOGY.md](TRAINING_METHODOLOGY.md).

## The Big Picture

The model is called `WindGatedSTGNN`. It combines two kinds of information:

- **Space:** relationships between stations at the same hour, handled by graph attention (GAT).
- **Time:** how each station changes over the 24-hour history, handled by a bidirectional LSTM and a GRU decoder with temporal attention.

It also uses temperature and humidity values supplied for the 24 forecast hours. It does not forecast the weather itself.

![Detailed view of the four stages, tensor sizes, and PM2.5 output](MODEL_DATA_FLOW.png)

The picture labels four model stages: spatial GAT, Bi-LSTM history encoder, GRU decoder with temporal attention, and weather fusion/output. This is the main network, not the four ablation experiments.

## 1. Stations Become Graph Nodes

The five selected monitoring stations are the graph's nodes. For each history hour, a node carries seven input features:

1. Standardized PM2.5.
2. Standardized temperature.
3. Standardized relative humidity.
4. Standardized wind speed.
5. Sine of wind direction.
6. Cosine of wind direction.
7. An imputation indicator.

For one example, the historical feature array is `X_history` with shape `(24, 5, 7)`: 24 hours, five stations, seven values per station. In a batch of size `B`, its shape is `(B, 24, 5, 7)`.

## 2. Each Hour Has A Directed Wind Graph

For each of the 24 history hours, the prepared data includes a binary `5 x 5` adjacency matrix. It describes which station can pass a message to which other station. The convention is:

$$
A_{t,i,j}=1 \quad\text{means source station }i\text{ can send a message to target station }j.
$$

So the graph input for one example has shape `(24, 5, 5)` and a batch has shape `(B, 24, 5, 5)`. Since wind can change, a station's allowed neighbors may differ from one history hour to the next.

![Actual station graph at the first history hour, plotted at the stations' latitude and longitude](STATION_GEOGRAPHIC_GRAPH.png)

For the map legend and plain-language explanation of each edge, see [STATION_MAP_AND_EDGES.md](STATION_MAP_AND_EDGES.md).

This image shows the first training example at **August 1, 2025, 00:00 UTC**. Its six stored directed edges are:

```text
S4 -> S1    S4 -> S3
S5 -> S1    S5 -> S2    S5 -> S3    S5 -> S4
```

The matrix uses source stations as rows and target stations as columns:

| Source \\ Target | S1 | S2 | S3 | S4 | S5 |
|---|---:|---:|---:|---:|---:|
| S1 | 0 | 0 | 0 | 0 | 0 |
| S2 | 0 | 0 | 0 | 0 | 0 |
| S3 | 0 | 0 | 0 | 0 | 0 |
| S4 | 1 | 0 | 1 | 0 | 0 |
| S5 | 1 | 1 | 1 | 1 | 0 |

For example, the `1` at row S4, column S1 means information may flow from S4 to S1. It does not mean S1 sends information back to S4.

### What “Wind-Aware” Means Here

The prepared-data metadata records a 45-degree half-angle wind cone and the direction convention above. The training code **loads** `Wind_Graphs.npy`; `graph_builder.py` converts its nonzero entries into PyTorch Geometric edges. The upstream code that calculates station bearings and creates the saved wind-cone edges is not present in this repository. Therefore, this guide can explain the saved graph and how the model uses it, but cannot verify the precise bearing formula or meteorological “from” versus “toward” convention used upstream.

The GAT layers add a self-loop for each station internally. Self-loops let a station use its own information; they are not stored as entries in `Wind_Graphs.npy`.

## 3. The Graph Is Converted For PyTorch Geometric

`adjacency_to_edge_index` finds each nonzero matrix cell and makes a pair of node indices. The first row of `edge_index` is the source and the second row is the target:

```text
adjacency entry A[i, j] = 1
              |
              v
edge_index contains [i, j]
              |
              v
PyG sends a message from node i to node j
```

For a batch, the implementation treats each `(example, hour)` as a separate graph. It offsets the five node IDs for each graph, so messages from one example/hour cannot accidentally connect to another. With batch size `B`, there are `B x 24` separate five-node graphs in the spatial operation.

## 4. Stage One: Spatial Graph Attention (GAT)

The input to a GAT operation is one station's feature vector plus the graph edges for that hour. For each target station, GAT calculates learned attention weights over its incoming neighbors and its self-loop. In simplified form, for one attention head:

$$
z_i=W x_i
$$

$$
e_{ij}=\operatorname{LeakyReLU}(a_s^Tz_i+a_t^Tz_j),\qquad
\alpha_{ij}=\operatorname{softmax}_{i\in\mathcal{N}^{-}(j)}(e_{ij})
$$

$$
h'_j=\phi\left(\sum_{i\in\mathcal{N}^{-}(j)}\alpha_{ij}z_i\right)
$$

In plain language:

- The graph determines **which messages are allowed**.
- GAT attention determines **how much each allowed message matters** for a target station.
- The target combines the weighted messages with its own self-loop message.

For a visual example, including what binary edges mean and actual saved-checkpoint attention weights, see [GAT_MESSAGE_GUIDE.md](GAT_MESSAGE_GUIDE.md).

![How a GAT message is allowed by a binary edge, weighted by attention, and aggregated at S1](GAT_MESSAGE_FLOW.png)

The actual spatial block has two `GATConv` layers:

| Layer | Input width | Heads | Combination | Output width |
|---|---:|---:|---|---:|
| First GAT | 7 | 2 heads, 16 each | Concatenate heads | 32 |
| ELU + dropout | 32 | | | 32 |
| Second GAT | 32 | 2 heads, 16 each | Average heads | 16 |

This is applied independently to each of the 24 hour graphs. The batch output is:

$$
(B,24,5,7)\xrightarrow{\text{GAT per hour}}(B,24,5,16)
$$

The 16 values are learned spatial features for one station at one history hour. They are not PM2.5 predictions yet.

## 5. Stage Two: Bidirectional LSTM Reads Time

After GAT, the code rearranges the data so each station becomes its own 24-step sequence:

$$
(B,24,5,16)\longrightarrow(B\times5,24,16)
$$

The bidirectional LSTM reads the known history in two directions: earlier-to-later and later-to-earlier. Each direction has hidden size 32, so their outputs are joined into 64 values for every history hour:

$$
(B\times5,24,16)\xrightarrow{\text{Bi-LSTM}}(B\times5,24,64)
$$

The encoder therefore builds a time-aware description of what happened at each station. Its final forward and backward hidden states are also combined and projected to initialize the GRU decoder.

![Actual Bi-LSTM input/output activations, forward and backward passes, cell gates, and GRU initialization](BILSTM_WORKING.png)

For the gate equations and a step-by-step explanation, see [BILSTM_GUIDE.md](BILSTM_GUIDE.md).

## 6. Stage Three: GRU Decoder And Temporal Attention

The decoder forecasts one hour at a time, repeating the same procedure 24 times. At forecast step `k`:

1. The current GRU state queries the 24 encoded historical hours.
2. Additive attention scores those hours and applies softmax to make weights that sum to one.
3. A weighted sum of the Bi-LSTM outputs forms a 64-value context for this forecast hour.
4. The GRU combines this context with the previous PM2.5 input and updates its 64-value hidden state.
5. A learned feedback layer creates an internal scalar to start the next decoder step.

Attention in this block is over **history hours for one station**. It is different from GAT attention, which is over **neighbor stations at one hour**.

The first previous-value input is the last historical standardized PM2.5 value. The subsequent feedback scalar is internal to the decoder; the final forecast is produced by the weather fusion head, not directly by this feedback layer. The normal training call uses the decoder's default teacher-forcing ratio of zero.

At all 24 steps, the decoder returns:

- a hidden state with 64 values for every station/hour;
- a history context with 64 values for every station/hour.

Both have batch shape `(B, 24, 5, 64)`.

## 7. Stage Four: Weather Fusion Creates PM2.5

For each station and each future hour, future temperature and humidity have two values. A learned linear layer projects them to eight values. The fusion head concatenates:

```text
GRU hidden state       64 values
Temporal context       64 values
Future weather         8 values
                       ---------
Fusion vector         136 values
```

A feed-forward prediction head maps `136 -> 64`, applies GELU and dropout, and maps `64 -> 1`. This final scalar is the model's standardized PM2.5 estimate for one station at one forecast hour. Stacking 24 hours and five stations produces:

$$
\hat{Y}_{scaled}\in\mathbb{R}^{B\times24\times5}
$$

Inference converts each scalar back to physical concentration using the PM2.5 training statistics:

$$
\hat{Y}_{\mu g/m^3}=\hat{Y}_{scaled}\,\sigma_{train}+\mu_{train}
$$

For one example this produces **120 PM2.5 concentration estimates**. The prediction file has a UTC timestamp, station ID, and predicted PM2.5 in `µg/m³` for every row. It is not an AQI score, and the regular prediction file does not contain an uncertainty interval.

![Example model output mapped to the five stations and plotted across all 24 forecast hours](FORECAST_OUTPUT.png)

The map colors show hour-24 predicted PM2.5; the table lists hours 1, 6, 12, 18, and 24; and the lower chart shows the full 24-hour forecast for each station. The complete 120-row table is in [FORECAST_OUTPUT_TABLE.csv](FORECAST_OUTPUT_TABLE.csv). See [FORECAST_OUTPUT.md](FORECAST_OUTPUT.md) for details and the regeneration command.

## What Is And Is Not In The Graph Model

**Implemented:** binary directed adjacency input; per-hour spatial GAT; self-loops added by PyG; per-station Bi-LSTM history encoder; additive temporal attention; GRU decoder; future-weather projection and fusion; one PM2.5 scalar per station/hour; masked Huber training loss; and inference-time inverse scaling.

**Not part of this implemented path:** a weather-forecasting LSTM, a live graph-building service, explicit graph downweighting for the imputation flag, AQI conversion, or an upstream bearing-to-edge implementation in this repository. Future temperature and humidity are passed in as prepared input values; experiments use ERA5 actuals as a perfect-forecast proxy.

## Related Files

| File | Role |
|---|---|
| `src/models/wind_gated_stgnn.py` | Wires the spatial, temporal, and fusion modules together. |
| `src/models/spatial_gat.py` | Applies two graph-attention layers to hourly station graphs. |
| `scripts/plot_gat_message_flow.py` | Generates the GAT message-flow diagram with actual attention weights. |
| `docs/GAT_MESSAGE_FLOW.png` | Visualizes binary edges, messages, and attention weights for target S1. |
| `docs/GAT_MESSAGE_GUIDE.md` | Explains message vectors, binary adjacency, attention weights, and aggregation. |
| `src/models/temporal_seq2seq.py` | Implements the Bi-LSTM, additive attention, and GRU decoder. |
| `scripts/plot_bilstm_flow.py` | Generates the Bi-LSTM activation and direction-flow diagram. |
| `docs/BILSTM_WORKING.png` | Actual S1 GAT embeddings and Bi-LSTM output activations. |
| `docs/BILSTM_GUIDE.md` | Explains the LSTM gates, bidirectional outputs, and GRU initialization. |
| `src/models/fusion.py` | Projects weather and creates one PM2.5 estimate per station/hour. |
| `scripts/plot_temporal_gru_fusion.py` | Generates the temporal-attention, GRU, and weather-fusion diagram. |
| `docs/TEMPORAL_GRU_FUSION.png` | Visualizes actual temporal-attention weights and the forecast decoder/fusion path. |
| `docs/TEMPORAL_GRU_FUSION_GUIDE.md` | Explains temporal attention, GRU equations/feedback, and fusion output. |
| `src/engine/graph_builder.py` | Converts adjacency matrices to PyG source/target edges. |
| `src/engine/losses.py` | Implements missing-target-safe Huber and MSE losses. |
| `scripts/predict.py` | Loads the trained model and exports PM2.5 predictions in `µg/m³`. |
| `scripts/plot_forecast_output.py` | Runs one saved model forecast and plots the map plus 24-hour station series. |
| `docs/FORECAST_OUTPUT.png` | Example checkpoint output shown on the station map and over time. |
| `docs/FORECAST_OUTPUT.md` | Explains the forecast visual and how to regenerate it. |
| `docs/FORMULAS_USED.md` | Full formula reference for model and evaluation math. |
