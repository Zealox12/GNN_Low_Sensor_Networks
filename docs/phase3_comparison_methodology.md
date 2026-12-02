# A–F Validation Comparison: Method and Model Inputs

## Model settings at a glance

- **Scaler:** train-only z-score normalization of the transformed PM2.5
  target, `(g(PM2.5) - mean_train) / std_train`. The transform `g` differs by
  variant; there is no single shared A–F scaler. Predictions are inverse
  transformed for metrics in µg/m³.
- **Loss:** masked Huber loss, `delta = 1.0`, averaged over observed target
  cells only.
- **History input:** `(B, 24, 5, 7)` for A/B/C/D and `(B, 24, 5, 11)` for F.
- **Other inputs:** graph `(B, 24, 5, 5)`; future weather
  `(B, 24, 5, 2)`.
- **Forecast target and model output:** both `(B, 24, 5)`; the mask has the
  same shape.
- **Weather mode:** oracle future ERA5 weather; no weather-prediction LSTM.

## What is being compared

The A–F comparison uses saved **validation predictions**, not a new evaluation
of the locked split:

- A, B, and C predictions come from `results/phase2/<variant>/seed_<seed>/`.
- D and F predictions come from `results/phase3/<variant>/seed_<seed>/`.
- Seeds 42, 43, and 44 are aggregated.
- A, B, and C are rescored on the common D/F validation keys. Each variant is
  therefore scored on the same **159,075 valid timestamp–station–horizon
  cells**. Their original Phase 2 scores on 161,835 cells remain in
  `results/phase2`.

The shared-mask aggregation is documented in
[`seed_aggregates_common_mask.md`](../results/phase3/seed_aggregates_common_mask.md).
The attached `train_validation_metrics.csv` is an A/B/C train-and-validation
summary; training rows from that file are not used in the A–F validation
comparison.

## Target scaling

There is **not one shared PM2.5 scaler** across A–F. Each variant uses its own
training-set PM2.5 mean and standard deviation after its dataset-specific
target transform. The model predicts in this standardized target space; final
validation metrics and prediction CSVs are converted back to µg/m³.

| Variant | Target transform before standardization | Inverse used for reported predictions |
|---|---|---|
| A | Raw PM2.5 | `z * std + mean` |
| B | `log1p(PM2.5)` | `max(expm1(z * std + mean), 0)` |
| C | Clip high values using the training-derived threshold, then `log1p` | `max(expm1(z * std + mean), 0)` |
| D, F | C-style clipped `log1p` target | `expm1(z * std + mean)`; no inverse clipping |

The per-run configs record the train-derived mean and standard deviation used
for inverse transformation:

| Variant | Mean | Standard deviation |
|---|---:|---:|
| A | 52.637129 | 43.499289 |
| B | 3.686743 | 0.809126 |
| C | 3.684156 | 0.803432 |
| D | 3.713261 | 0.778304 |
| F | 3.713261 | 0.778304 |

These are **target** normalization statistics, not a claim that every input
feature uses those same values. The runner loads the already-prepared feature
arrays; it does not fit a new general-purpose `StandardScaler` during model
training.

## Loss function

Training uses **masked Huber loss** with `delta = 1.0`, evaluated on the
standardized PM2.5 targets. Missing target cells are excluded by the target
mask, and the loss is averaged over observed cells only.

For these A–F runs, the model uses oracle future weather (`Future_Meteo` from
ERA5 actuals) and `use_weather_lstm = false`. Thus the optimized objective is
the masked PM2.5 forecast loss alone; there is no weather-LSTM auxiliary loss.

## Model input and output shapes

Here, `B` is the batch size (normally 32, except possibly the final batch),
`T_in = 24`, `T_out = 24`, and A–F use `N = 5` stations.

| Tensor | A/B/C/D shape | F shape | Meaning |
|---|---|---|---|
| `X_history` | `(B, 24, 5, 7)` | `(B, 24, 5, 11)` | 24 hours of node features |
| `Wind_Graphs` | `(B, 24, 5, 5)` | `(B, 24, 5, 5)` | Hourly station adjacency matrices |
| `Future_Meteo` | `(B, 24, 5, 2)` | `(B, 24, 5, 2)` | Forecast-period temperature and humidity |
| `Y_target` | `(B, 24, 5)` | `(B, 24, 5)` | Standardized PM2.5 target |
| `Y_mask` | `(B, 24, 5)` | `(B, 24, 5)` | 1 for an observed target, 0 otherwise |
| Model output | `(B, 24, 5)` | `(B, 24, 5)` | 24-hour PM2.5 prediction per station |

The seven-channel input is used by A/B/C/D. F has eleven channels: the seven
base channels plus hour and day sine/cosine time features. A/B/C use
forward-filled inputs; D/F use zero-filled PM2.5 inputs with an explicit
missingness mask.

## Optional static-distance graph for A/B/C

`scripts/run_phase2.py` accepts `--graph-mode {dynamic,static}` for A/B/C;
`dynamic` remains the default. Static mode builds a dense Gaussian adjacency
from `stations_selected.csv` Haversine distances, using the standard deviation
of off-diagonal distances as its scale and no distance cutoff. Each history
hour uses that matrix with the `imputed_flag`-derived history availability mask
applied by column; self-loops remain 1. Static mode does not load
`Wind_Graphs.npy`, and it leaves `Y_mask` unchanged. The static run outputs are
isolated under `results/phase3/<variant>/static/seed_<seed>/`; the shared
unmasked base matrix is saved as `adjacency_static.npy` in the variant's
`static` directory.

For a single dataset window, omit the leading batch dimension: history is
`(24, 5, 7)` for A/B/C/D or `(24, 5, 11)` for F, graphs are `(24, 5, 5)`,
future weather is `(24, 5, 2)`, and targets, masks, and predictions are
`(24, 5)`.

## Weather-model clarification

All variants in this comparison use **oracle future weather**, not a
weather-prediction LSTM. Actual future ERA5 temperature and humidity are
provided as model inputs for the 24-hour forecast horizon. This is an
evaluation/training assumption and should not be interpreted as a
weather-LSTM forecast.

## Implementation references

- [`target_transforms.py`](../src/engine/target_transforms.py): target inverse transforms and metadata statistics.
- [`losses.py`](../src/engine/losses.py): masked Huber implementation.
- [`training.py`](../src/engine/training.py): masked forecast-loss training path.
- [`wind_gated_stgnn.py`](../src/models/wind_gated_stgnn.py): accepted feature widths and model output shape.
- [`continuous_dataset.py`](../src/engine/continuous_dataset.py): D/F window tensor construction.
- [`aggregate_phase3.py`](../scripts/aggregate_phase3.py): common-mask rescoring and validation aggregation.
