# Karachi PM2.5 Forecasting Project Guide

For the equations behind preprocessing, graph attention, recurrent layers, losses, optimizer, metrics, and baselines, see [FORMULAS_USED.md](FORMULAS_USED.md).
For a step-by-step explanation of how the GNN is built, see [GNN_BUILD_GUIDE.md](GNN_BUILD_GUIDE.md).

## The Short Version

This project uses recent pollution readings, weather, and relationships between five Karachi monitoring stations to estimate PM2.5 for the next 24 hours.

PM2.5 is a measure of very small particles in the air. The project predicts its concentration in **micrograms per cubic metre (µg/m³)**. It does not predict weather: weather is supplied as an input to help predict pollution.

The main model is a **wind-aware spatio-temporal graph neural network (ST-GNN)**. In everyday terms, it learns:

- how nearby stations relate to one another;
- which stations may affect another station under the current wind direction;
- how each station's recent history changes over time; and
- how weather expected during the forecast period relates to PM2.5.

The repository also contains **four ablation variants**. These are controlled versions of the same model with one part removed or changed. They help test whether that part is useful. They are not four completely separate model architectures.

## What Goes In And What Comes Out

Each training example is a rolling 48-hour period:

1. **Input history:** the 24 hours immediately before the forecast.
2. **Prediction period:** the next 24 hours, which are the target values used during training and evaluation.

There are five stations, so a prediction contains 24 hourly values for each of five stations: **120 station-hour predictions**. In model tensor notation, the forecast has shape `(batch, 24, 5)`.

| Input or output | Shape for one example | What it contains |
|---|---:|---|
| `X_history` | `(24, 5, 7)` | Seven historical features for each hour and station. |
| `Wind_Graphs` | `(24, 5, 5)` | A directed station-to-station connection matrix for each historical hour. |
| `Future_Meteo` | `(24, 5, 2)` | Temperature and humidity for each forecast hour and station. |
| `Y_target` | `(24, 5)` | PM2.5 values the model is trained to predict. |
| `Y_mask` | `(24, 5)` | Marks which target readings are observed and should count in the loss. |

The batch dimension is added by the data loader. For example, a batch of 16 history windows has `X_history` shape `(16, 24, 5, 7)`.

### The Seven Historical Features

The order is important because the model expects exactly these seven channels:

1. PM2.5, scaled using training-set statistics.
2. Temperature, scaled.
3. Relative humidity, scaled.
4. Wind speed, scaled.
5. Wind direction represented by its sine.
6. Wind direction represented by its cosine.
7. An imputation flag indicating a filled-in input value.

Sine and cosine let the model represent circular directions correctly. For example, directions just below and just above 360 degrees are close in reality, even though their numeric degree values appear far apart.

The target is also stored in scaled units for training. For reports and forecasts it is converted back to µg/m³ using the PM2.5 training mean and standard deviation.

### Missing Readings

Some PM2.5 targets are missing. The project keeps those target values missing and uses `Y_mask` so they do not affect training loss or evaluation metrics. In other words, the model is not rewarded or penalized for a target that was never observed.

Input features are prepared so the model input tensor contains finite numbers, and the imputation flag tells the model which values were filled in. The flag is an ordinary input feature: there is **no separate rule that automatically blocks imputed readings from influencing neighboring stations**.

## Where The Data Comes From

The prepared dataset covers **August 1, 2025 through August 31, 2026**, at five selected Karachi stations. It contains station PM2.5 observations and weather fields prepared for the model. The experiment metadata identifies ERA5 actual weather values as the source used for the future-weather input.

That last point matters: ERA5 actual weather is used as a **perfect-forecast proxy** in the saved experiments. A real forecast will be less accurate, so these experiments do not fully reproduce live forecasting conditions. The project currently expects prepared input arrays at inference time; it does not fetch current OpenAQ readings or live weather forecasts itself.

The data is divided chronologically:

| Split | Windows |
|---|---:|
| Training | 6,375 |
| Validation | 1,085 |
| Test | 1,878 |

Each example uses 24 history hours plus 24 target hours. A 48-sample-start gap is kept at split boundaries so retained history/target windows do not overlap. The model and scaler are fit using training data; validation is used to choose a checkpoint, and test is held back for evaluation.

## How The Wind Graph Works

Think of the five stations as five points on a map. A graph is a set of arrows that says which station may send information to which other station.

For every historical hour, preprocessing creates a directed `5 x 5` adjacency matrix from wind direction and station locations. The graph uses a 45-degree wind cone. If `A[source, target]` is 1, information may flow from the source station to the target station for that hour. If it is 0, that message is not sent through the graph.

The graph is **wind-directed**, but the stored connections are binary; the learned attention mechanism decides how much to use each available neighbor. The graph changes with the hourly wind conditions. The GAT layers also add self-connections, so each station can use its own information even when it has no incoming neighbor edges.

An optional strict-data experiment removes outgoing edges from a station after its PM2.5 sensor has been missing for too long. The 6-hour and 12-hour cutoffs are separate prepared-data variants. They stop a stale station from sending messages to other stations; they do not remove that station's self-connection.

### Real Station And Model Diagram

This visualization uses the graph from the first training example at the **start of its history window: August 1, 2025, 00:00 UTC**. It shows the same links in three ways: a readable schematic network, the exact source-by-target adjacency matrix, and the stations' relative real-world positions. This start-hour graph has six directed links. The encoded direction value is decoded from the stored sine/cosine features. Arrows show which messages are allowed, not how strongly GAT learns to weight them; links can change each hour.

![Readable wind-directed station network, exact adjacency matrix, and actual station positions](STATION_WIND_GRAPH.png)

Use the schematic network to follow the arrows and the inset to compare station locations. The matrix is the source of truth: row `S2`, column `S1` equal to 1 means station 2 may send a message to station 1 for this hour. GAT adds self-loops inside the layer, which are not included in the saved adjacency matrix.

## How The Main Model Is Built

The main model is called `WindGatedSTGNN`. Its layers handle different jobs:

1. **Spatial GAT:** At each of the 24 history hours, two graph-attention layers process the station features. Attention is learned from data, but messages can only follow the edges allowed by that hour's wind graph. The result is a spatial representation for every station and hour.
2. **Bi-LSTM encoder:** Each station's 24 spatial representations are read as a time sequence. The bidirectional LSTM reads the sequence in both directions within the known history and summarizes patterns over time.
3. **GRU decoder with temporal attention:** The decoder produces one hidden state for each of the next 24 hours. Its additive attention can focus on the most relevant parts of the station's historical sequence for each forecast step. It starts from the most recent observed PM2.5 value and then uses a learned feedback value as it steps forward.
4. **Weather fusion and prediction head:** For each forecast hour, the model combines the decoder state, the historical attention context, and a small learned representation of that hour's temperature and humidity. A feed-forward layer outputs one scaled PM2.5 estimate per station.

In shorthand:

```text
24-hour station history + hourly wind graphs
                  |
                  v
        Graph Attention (GAT)
                  |
                  v
       Bi-LSTM history encoder
                  |
                  v
   GRU forecast decoder + attention
                  |                 \
                  |                  + future-hour temperature/humidity
                  v
           fusion and output
                  |
                  v
      24-hour PM2.5 forecast
```

The trained model has about 60,618 trainable parameters in its default configuration. It returns `(batch, 24, 5)` forecasts. The prediction script converts them back to raw µg/m³ and writes one row per forecast hour and station.

### Detailed Data Flow

![Detailed model data flow from historical inputs through the spatial GAT, Bi-LSTM, GRU decoder, weather fusion, and PM2.5 output](MODEL_DATA_FLOW.png)

The four numbered blocks are the four stages of the **full forecasting network**. They are not the four ablation experiments described below.

1. **Spatial GAT, across stations:** The input history has shape `(B,24,5,7)`, and the wind graphs have shape `(B,24,5,5)`. For each of the 24 hours, the two GAT layers let each station combine its own features with messages from graph-connected stations. The first layer has two 16-value heads combined into 32 values; the second layer uses two heads averaged into 16 values. PyG adds self-loops, so a station can still use its own features. The result is `(B,24,5,16)`. The graph decides which messages are allowed; learned GAT attention decides how strongly to use each allowed message.
2. **Bi-LSTM encoder, across history:** The model rearranges the data into one sequence per station: `(B,24,5,16)` becomes `(B x 5,24,16)`. The bidirectional LSTM reads the known 24-hour history forward and backward. With 32 hidden values in each direction, it produces a 64-value representation for each historical hour: `(B x 5,24,64)`. Its final forward/backward states also initialize the GRU decoder.
3. **GRU decoder and temporal attention, across forecast steps:** For each of the 24 forecast hours, the current GRU state scores the 24 encoded history hours. Softmax turns those scores into attention weights, and their weighted sum is that step's 64-value history context. The decoder starts from the last historical standardized PM2.5 value. At each step, it combines that previous value with the context and updates its 64-value GRU state. A learned feedback layer supplies an internal value for the next step. The decoder returns a 64-value state and 64-value context for each station and forecast hour.
4. **Future-weather fusion and prediction head:** For each future hour and station, the two weather values (temperature and humidity) are projected to eight learned values. These are joined with the 64-value GRU state and 64-value temporal context, giving 136 values. A small neural network maps `136 -> 64 -> 1`. That one value is the predicted **standardized PM2.5** for that station and forecast hour. The full output shape is `(B,24,5)`.

The two attention mechanisms answer different questions: **GAT attention** compares connected stations at one hour; **temporal attention** compares the 24 historical hours for one station while making one future-hour prediction.

### What The Output Means

The neural network's direct output is a scaled number, not yet in familiar pollution units. During inference, `predict.py` reverses the training scaling for PM2.5:

```text
PM2.5 in µg/m³ = predicted scaled PM2.5 x training standard deviation + training mean
```

Each final number estimates the PM2.5 concentration at **one station at one forecast hour**. For one input window, the result is 24 hours x 5 stations = **120 estimates**. The CSV contains one row per estimate with these fields:

| Output field | Meaning |
|---|---|
| `timestamp_utc` | Forecast hour in UTC. |
| `station_id` | Station the estimate belongs to. |
| `pm25_predicted_ug_m3` | Estimated PM2.5 concentration in micrograms per cubic metre. |

This value is a PM2.5 concentration. It is **not** an AQI score or health category, and the regular prediction CSV does not include a probability or uncertainty interval. During training, `Y_target` contains the observed future PM2.5 values and `Y_mask` marks which targets are available for calculating the loss; those labels are not needed as inputs when making a new forecast.

One important difference from the reference architecture image: this implementation does **not** contain a separate weather-prediction LSTM. It receives future temperature and humidity in `Future_Meteo` and fuses them with the decoded station features.

## The Four Ablation Variants

The full model is the reference. The four variants below each change one choice so its contribution can be compared.

| Variant | What changes | What the comparison asks |
|---|---|---|
| **No graph** | Bypasses the spatial GAT and sends historical station features directly to the temporal model. | Do graph messages between stations help? |
| **No temporal attention** | Keeps the graph and recurrent layers, but averages the encoded history instead of learning an attention-weighted context for each forecast step. | Does the decoder benefit from selecting relevant history hours? |
| **No future weather** | Removes future temperature and humidity from the fusion layer. | Does target-hour weather help PM2.5 forecasts? |
| **Full model with MSE** | Keeps the full architecture but uses masked mean squared error instead of masked Huber loss. | Does the training loss choice affect results? |

The full model with Huber loss is the comparison reference, not one of the four changed variants. The simple `last value` and `same-hour yesterday` methods are additional baselines, not neural networks: they forecast by copying a recent observed PM2.5 value.

## Training And Evaluation

The default training setup uses:

- **Masked Huber loss:** less sensitive to large individual errors than squared error, while still penalizing inaccurate predictions.
- **AdamW optimizer:** updates model parameters to reduce training loss.
- **Gradient clipping:** limits unusually large training updates.
- **Learning-rate reduction and early stopping:** training slows when validation stops improving and keeps the best validation checkpoint.
- **Chronological batches:** samples are not shuffled across time.

The model's main scores are:

- **MAE:** average absolute prediction error; lower is better.
- **RMSE:** gives larger errors more weight; lower is better.
- **R²:** compares the model with a constant-mean predictor; higher is generally better.

Metrics are calculated only for observed targets and reported in raw µg/m³. Results are not yet strong enough to claim that the graph model is better than a simple time-based forecast. The progress report's strict train-only-scaler test run reports MAE **7.739 µg/m³** for the full ST-GNN and **4.203 µg/m³** for same-hour-yesterday. A separate initial-scaler ablation run reported that removing the graph improved its test score; that result is a useful warning, not proof that graphs always hurt. These are individual runs, and the test period has a seasonal shift.

## What Is Implemented, And What Is Not

**Implemented:** prepared-data loading; chronological split preparation; train-only scaling option; directed hourly wind graphs; GAT, Bi-LSTM, GRU, temporal attention and weather fusion; masked Huber and MSE losses; four ablation variants; baselines; evaluation by overall score, horizon, and station; model checkpoints; and inference from prepared arrays.

**Not currently implemented:** live fetching of station or weather data; a production forecast-data preparation service; a saved attention visualization; an explicit mechanism that blocks or downweights imputed values in graph messages; and evidence that the ST-GNN beats the same-hour-yesterday baseline.

There are older project notes in the repository that describe the initial dummy-data prototype. The current training path uses the prepared five-station handoff dataset and the shapes/features described in this guide.

## How To Run The Main Workflow

Run these from the project root with the project Python environment active:

```powershell
# Prepare chronological train, validation, and test data
python scripts/prepare_handoff_t0.py

# Train the main model
python scripts/train_model.py --epochs 60 --batch-size 32 --patience 10 --device auto

# Evaluate the trained model and simple baselines
python scripts/evaluate_model.py --device auto
python scripts/evaluate_baselines.py

# Train and compare the ablation variants
python scripts/run_ablations.py --device auto
```

For inference, provide three prepared NumPy arrays for the latest window: `X_history.npy`, `Wind_Graphs.npy`, and `Future_Meteo.npy`. Each can omit the batch dimension. The prediction command writes 120 forecast rows for the 24 hours and five stations.

Regenerate the detailed model-flow image with Matplotlib:

```powershell
python scripts/plot_model_data_flow.py
```

Regenerate the station and GNN diagram with the repository's prepared data:

```powershell
python scripts/plot_station_wind_graph.py
```

## Main Code And Results

| File or folder | Purpose |
|---|---|
| `src/models/wind_gated_stgnn.py` | Connects the model's spatial, temporal, and fusion parts. |
| `src/models/spatial_gat.py` | Applies graph attention over station connections. |
| `src/models/temporal_seq2seq.py` | Encodes history and decodes the 24 forecast steps. |
| `src/models/fusion.py` | Combines decoder information with future weather and predicts PM2.5. |
| `src/engine/handoff_dataset.py` | Loads prepared arrays and returns model inputs, targets, and masks. |
| `src/engine/training.py` | Training loop, optimizer, validation, and checkpoint selection. |
| `scripts/prepare_handoff_t0.py` | Builds non-overlapping chronological splits and seven-feature inputs. |
| `scripts/plot_model_data_flow.py` | Generates the detailed model-stage, shape, and output diagram. |
| `scripts/plot_station_wind_graph.py` | Generates the readable station network, exact adjacency matrix, and real-location inset. |
| `scripts/run_ablations.py` | Trains the controlled model variants. |
| `scripts/predict.py` | Runs forecasts from prepared arrays and writes CSV or JSON. |
| `docs/STATION_WIND_GRAPH.png` | Generated visual of the hourly station graph and its real locations. |
| `docs/MODEL_DATA_FLOW.png` | Detailed model data flow and output meaning. |
| `artifacts/` | Saved model checkpoints and scaler metadata. |
| `results/` | Training history, metrics, and evaluation outputs. |
