# Karachi Wind-Aware ST-GNN Progress Report

**Project:** Hourly PM2.5 forecasting for five Karachi stations, 24-hour history to 24-hour horizon  
**Report date:** 2026-10-05  
**Status:** Core implementation, GPU training, strict train-only normalization, stale-sensor outgoing-edge cutoff variants, expanding monthly validation, evaluation, ablations, and prepared-input inference completed. Attention visualization, leave-one-station-out testing, and live API fetching remain outstanding.

## Executive Summary

A PyTorch/PyTorch Geometric spatio-temporal forecasting pipeline is implemented for five stations. The model combines per-hour wind-directed graph attention, a per-station Bi-LSTM encoder, a GRU decoder with additive attention, and target-hour weather features. Missing PM2.5 targets remain NaN in the data and are excluded through a NaN-safe masked Huber loss.

The project was run on an NVIDIA GeForce RTX 4050 Laptop GPU after installing CUDA-enabled PyTorch and matching PyG extensions. A strict train-only scaler rebuild and expanding monthly validation were completed after the initial run. On the strict-normalized data, the validation-selected checkpoint has test MAE **7.739 µg/m³** and RMSE **9.455 µg/m³**. It does **not** beat same-hour-yesterday (MAE **4.203**, RMSE **6.263 µg/m³**). The strict-scaler result is worse than the initial run and should be treated as the current corrected result.

## Data Preparation And Loader

The uploaded source handoff at `data/processed/handoff/` was retained. T0 writes a derived dataset to `data/processed/handoff_t0/` using `scripts/prepare_handoff_t0.py`.

- Five station IDs: `4791924`, `4814327`, `4837113`, `4932783`, `4985886`.
- Forecast input: 24 hourly steps; output target: the following 24 hourly steps.
- Chronological sample counts: train 6,375; validation 1,085; test 1,878.
- The script skips 48 sample starts at each train/validation and validation/test boundary and asserts the retained 48-hour history-plus-target windows do not overlap.
- Wind direction input changed from a single normalized direction channel to sine and cosine channels. The input feature count is now `F=7`.
- The saved graph arrays were kept unchanged, with shape `(S,24,5,5)`, dtype `int8`, and directed adjacency convention `A[source,target]`. GAT layers add self-loops.
- `src/engine/handoff_dataset.py` loads arrays and returns `(X, A, Fmeteo, Y, M)` in batches. Loaders do not shuffle chronology.

Shapes per sample are `X=(24,5,7)`, `A=(24,5,5)`, `Fmeteo=(24,5,2)`, `Y=(24,5)`, and `M=(24,5)`. Inputs contain no NaNs; target NaNs are retained and correspond to zero mask entries.

A preprocessing audit of `stage1_raw_with_nan.csv` found maximum consecutive raw PM2.5 gaps by station of **433, 274, 651, 577, and 724 hours**. Input imputation flags are retained. Such long gaps should be treated cautiously; the model does not impute target values.

### Strict Scaler Rebuild

The initial T0 run retained the original scaler, which had been fit before validation was carved out. To remove that leakage, `scripts/prepare_handoff_t0.py --output data/processed/handoff_t0_strict --strict-train-scaling` writes a separate strict dataset. It inverts the source-standardized arrays using verified original statistics, then fits PM2.5 from observed raw readings and weather from the completed/imputed weather stage, restricted to timestamps included in retained training windows. The strict means/stds are recorded in `data/processed/handoff_t0_strict/meta/handoff_info.json` and `scaler.json`. The original `handoff_t0` artifacts were left untouched.

Strict-scaler statistics are PM2.5 mean/std **53.5109 / 44.1581**, temperature **25.2316 / 5.2142**, humidity **63.8104 / 21.5487**, and wind speed **4.0575 / 1.8635**. Observed normalized train targets have mean `0.0066`; masks still match target NaNs and model inputs contain no NaNs. Validation/test labels do not participate in scaler fitting.

## Model Implementation

- `src/engine/graph_builder.py`: converts a directed adjacency matrix into PyG `edge_index` and offsets batched graph node IDs for flattened `(B,T,N)` graphs.
- `src/models/spatial_gat.py`: batches hourly station graphs and applies two GAT layers. Intermediate attention heads are concatenated; output heads are averaged. Attention weights can be returned for inspection.
- `src/models/temporal_seq2seq.py`: encodes each station's 24-hour graph embedding sequence with a bidirectional LSTM, then decodes 24 forecast steps with a GRU and additive attention. Mask-aware teacher forcing is supported.
- `src/models/fusion.py`: fuses decoder features, attention context, and projected target-hour weather to generate standardized PM2.5 predictions.
- `src/engine/losses.py`: masked Huber (default, delta 1 in z-space) and masked MSE. Targets are sanitized before error computation and excluded with `torch.where`; no `NaN * 0` masking.
- `src/models/wind_gated_stgnn.py`: master module wires the spatial, temporal, and fusion blocks. The default model has **60,618 trainable parameters**.

The model accepts `(B,24,N,7)`, `(B,24,N,N)`, and `(B,24,N,2)` inputs and returns `(B,24,N)` standardized PM2.5 forecasts. A real two-sample batch produced `(2,24,5)` finite forecasts and attention coefficient shape `(532,2)`.

## Tests And Training

The test suite contains **9 passing tests**, covering:

- Directed source-to-target graph conversion, batched offsets, and empty graphs.
- Spatial GAT output shape and attention normalization per target node/head.
- Temporal encoder/decoder output shapes and finite output under teacher forcing.
- Fusion output shape.
- Masked MSE toy case: prediction `[105,95,30]`, target `[110,NaN,25]`, mask `[1,0,1]` gives loss **25**.
- Masked Huber finite gradients and all-zero-mask loss **0**.
- Full model forward/backward with finite gradients.

The 64-sample overfit diagnostic ran for 100 epochs and reached best masked Huber **0.0111** in standardized target units. It decreased from 0.1309 on the first epoch but was not literally zero.

Full training uses chronological batches, AdamW, ReduceLROnPlateau, gradient clipping, deterministic seeds, and early stopping/checkpoint selection using validation masked loss. The initial scaler run selected epoch 7 with validation Huber `0.022216`. The strict-scaler GPU run stopped at epoch 21 and selected epoch 11 with validation Huber **0.030632**. Its checkpoint is `artifacts/checkpoints_strict/wind_gated_stgnn_strict.pt`; its history is `results/strict_scaler/training_history.csv`.

## Baseline And Model Metrics

Metrics below are masked and reported in raw PM2.5 units (µg/m³).

| Split | Method | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Validation | Last value | 7.178 | 12.677 | 0.1682 |
| Validation | Same-hour yesterday | 6.494 | 11.666 | 0.2955 |
| Validation | Train-target mean | 29.981 | 32.309 | -4.4035 |
| Validation | Wind-aware ST-GNN | 7.269 | 11.202 | 0.3504 |
| Test | Last value | 5.706 | 8.453 | 0.3673 |
| Test | Same-hour yesterday | 4.203 | 6.263 | 0.6526 |
| Test | Train-target mean | 32.232 | 33.833 | -9.1374 |
| Test | Wind-aware ST-GNN | 6.651 | 8.608 | 0.3438 |

### Strict-Scaler Results

| Split | Method | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Validation | Last value | 7.178 | 12.677 | 0.1682 |
| Validation | Same-hour yesterday | 6.494 | 11.666 | 0.2955 |
| Validation | Train-target mean | 29.981 | 32.309 | -4.4035 |
| Validation | Wind-aware ST-GNN | 7.759 | 11.759 | 0.2842 |
| Test | Last value | 5.706 | 8.453 | 0.3673 |
| Test | Same-hour yesterday | 4.203 | 6.263 | 0.6526 |
| Test | Train-target mean | 32.232 | 33.833 | -9.1374 |
| Test | Wind-aware ST-GNN | 7.739 | 9.455 | 0.2083 |

The strict model fails to beat last-value or same-hour-yesterday on test. The baseline predictions are in raw units and are unchanged by target renormalization.

## Stale-Sensor Edge Cutoff

To reduce stale PM2.5 messages from long-missing sensors, `scripts/apply_stale_sensor_edge_cutoff.py` builds separate graph variants from the strict-normalized dataset using raw stage-1 PM2.5 missing streaks. For each hourly graph, if the consecutive raw PM2.5 missing streak for source station `i` is greater than the selected cap, all outgoing `A[i,:]` edges are zeroed. Other adjacency rows, features, weather, targets, and masks are preserved. GATConv still adds self-loops, so a cut-off station retains its own self-message but sends no messages to other stations.

- 6-hour variant: `data/processed/handoff_t0_strict_gap6/`; removed 194,496 of 1,037,265 stored edges across overlapping samples (18.75%).
- 12-hour variant: `data/processed/handoff_t0_strict_gap12/`; removed 186,072 of 1,037,265 stored edges (17.94%).
- Strict validation MAE: uncut graph 7.759; 6-hour cap 7.173; 12-hour cap 7.122 µg/m³.
- Validation selected the 12-hour cap (validation Huber 0.027728 vs. 0.028161 for 6-hour).
- Selected 12-hour test MAE/RMSE: **6.651 / 8.519 µg/m³**. Same-hour-yesterday remains better at **4.203 / 6.263 µg/m³**. Test was evaluated after selecting the cap on validation.

The cutoff unit tests verify that only outgoing edges of stale sources are removed and that a streak equal to the cap is not cut; all 11 project tests pass. Strict cutoff metrics, history, and baseline-overlaid plots are in `results/strict_scaler/gap6/` and `results/strict_scaler/gap12/`.

The same-hour-yesterday and last-value results closely reproduce the provided reference values. The supplied train-mean test MAE reference was 26.99; the implemented, explicitly train-only mean is computed from observed targets in the T0 train split (mean **53.801 µg/m³**) and yields test MAE **32.232**. The exact definition behind the supplied 26.99 value is unresolved; no test-informed constant was substituted.

The test set covers the June–August 2026 seasonal period and is distribution-shifted relative to training. It was evaluated after checkpoint selection, not used to tune training. Results should be interpreted with that seasonal shift in mind.

## Ablations

Each trained ablation checkpoint was selected using its validation loss. Reported test results:

| Variant | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| Full ST-GNN, Huber | 6.651 | 8.608 | 0.3438 |
| No graph | 6.254 | 7.948 | 0.4406 |
| No temporal attention | 7.749 | 9.413 | 0.2152 |
| No future weather | 7.295 | 8.846 | 0.3070 |
| Full model, MSE | 7.344 | 9.164 | 0.2563 |

For this run, graph message passing did not improve over the no-graph variant. Removing temporal attention or target-hour weather also worsened test results; MSE was worse than Huber. These are single runs and should not be treated as statistically conclusive.

## Expanding Monthly Validation

`scripts/walk_forward_validation.py` performs three chronological validation folds. It starts from the strict training split, then adds eligible earlier validation-month samples to the historical training set for subsequent folds. It purges prior-month samples whose 48-hour windows would overlap the current validation windows and asserts disjointness. The scaler remains frozen at its initial strict train-only fit; validation/test months do not affect scaler statistics. Each fold selects its checkpoint using that month's validation loss. Test data is not used in this analysis.

| Validation target month | Train samples | Validation samples | ST-GNN MAE | Yesterday MAE |
|---|---:|---:|---:|---:|
| 2026-04 (partial) | 6,375 | 105 | 6.530 | 4.129 |
| 2026-05 | 6,433 | 744 | 9.637 | 6.759 |
| 2026-06 (partial) | 7,177 | 236 | 8.790 | 6.646 |

The model loses to same-hour-yesterday on all three expanding-window folds. Detailed results are in `results/strict_scaler/walk_forward/walk_forward_monthly_metrics.csv`; the comparison plot is `results/strict_scaler/walk_forward/walk_forward_monthly_mae.png`.

## GPU Environment

- GPU: NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB reported memory.
- Installed stack: PyTorch `2.0.1+cu118`, PyG `2.3.0`, matching `pt20cu118` extension wheels, NumPy `1.26.0`.
- CUDA device availability and model forward/backward were verified; GPU training and evaluation completed.
- `pip check` reported no broken requirements.
- CUDA wheel selections are documented in `requirements.txt`.

## Evaluation Artifacts

- `results/baselines_overall.csv`: baseline overall metrics.
- `results/baselines_by_horizon.csv`: baseline metrics by forecast step.
- `results/model_metrics_overall.csv`: model and baseline overall comparison.
- `results/model_metrics_by_horizon.csv`: masked metrics per forecast horizon.
- `results/model_metrics_by_station.csv`: masked metrics per station.
- `results/ablation_metrics.csv`: ablation comparison.
- `results/model_predictions_test.png`: example test predictions for three stations.
- `results/model_error_by_horizon.png`: ST-GNN test MAE by horizon.
- `results/training_history.csv`, `results/overfit_history.csv`: training logs.
- `results/strict_scaler/`: strict-scaler metrics, training history, and baseline-overlaid plots.
- `results/strict_scaler/walk_forward/`: expanding-window monthly validation metrics and plot.
- `results/strict_scaler/gap6/`, `results/strict_scaler/gap12/`: stale-edge cutoff training histories, metrics, and plots.

## Inference And Packaging

- `artifacts/checkpoints/wind_gated_stgnn.pt`: validation-selected full-model checkpoint.
- `artifacts/checkpoints/overfit_64.pt`: 64-sample diagnostic checkpoint.
- `artifacts/checkpoints/ablation_*.pt`: trained ablation checkpoints.
- `artifacts/scaler.json`: scaler statistics and feature order.
- `scripts/predict.py`: loads prepared latest-window arrays, checkpoint, and scaler, then writes 24 hourly predictions for five stations (120 rows) to CSV or JSON.
- Inference was smoke-tested on CUDA using an actual prepared window; output shape was `(24,5)`.
- Setup, train/evaluate/ablation commands, and inference input shapes are documented in `README.md`.

## Remaining Work

1. **Improve against temporal baselines:** the strict full and stale-edge models still lose to yesterday on test. Further experiments should be selected using validation/walk-forward results.
2. **Visualize GAT attention:** return values are supported, but saved attention plots and self-loop-versus-neighbor summaries do not exist yet.
3. **Test/implement explicit imputation gating:** the imputation flag is an input feature, but explicit edge gating by flag has not been implemented.
4. **Add optional leave-one-station-out evaluation:** not implemented.
5. **Add operational fetching:** inference currently requires prebuilt arrays; live OpenAQ observations, Open-Meteo forecasts, short-gap filling, graph construction, and scheduled forecast delivery are not wired into the CLI.
6. **Clarify train-mean reference:** identify the exact statistic/split behind the supplied test MAE 26.99; this run's explicitly train-only observed-target mean yields test MAE 32.232.
