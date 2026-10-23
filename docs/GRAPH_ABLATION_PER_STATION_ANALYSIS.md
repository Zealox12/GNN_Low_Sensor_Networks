# Graph Ablation and Per-Station Analysis

**Date:** 2026-10-06  
**Dataset:** Strict train-only scaler, 12-hour stale-edge cutoff (`handoff_t0_strict_gap12`)  
**Models:** Full ST-GNN, no-graph, same-hour-yesterday, and last-value persistence

## Setup

`use_graph=False` bypasses `SpatialGAT` completely and sends `X_history` directly into the Bi-LSTM/GRU-attention/weather-fusion path. The no-graph model was trained with seed 42, masked Huber loss, batch size 32, learning rate `1e-3`, and patience 6. Its checkpoint is `artifacts/checkpoints/no_graph.pt`.

The full-model comparator is the 12-hour stale-edge checkpoint at `artifacts/checkpoints_strict/gap12/wind_gated_stgnn_gap12.pt`. Both models use the same strict train/validation/test split and train-only scaler.

## Pooled Metrics

Pooled metrics combine all valid sample × horizon × station target values under the target mask.

| Split | Model | MAE (µg/m³) | RMSE (µg/m³) | R² |
|---|---|---:|---:|---:|
| Validation | Full ST-GNN | 7.122 | 11.240 | 0.3460 |
| Validation | No graph | 6.396 | 10.220 | 0.4593 |
| Validation | Same-hour yesterday | 6.494 | 11.666 | 0.2955 |
| Validation | Last value | 7.178 | 12.677 | 0.1682 |
| Test | Full ST-GNN | 6.651 | 8.519 | 0.3573 |
| Test | No graph | 4.974 | 6.855 | 0.5838 |
| Test | Same-hour yesterday | 4.203 | 6.263 | 0.6526 |
| Test | Last value | 5.706 | 8.453 | 0.3673 |

## Station-Macro Metrics

Station-macro metrics are the arithmetic mean of the five per-station masked metrics. They are not pooled metrics.

| Split | Model | Macro MAE (µg/m³) | Macro RMSE (µg/m³) | Macro R² |
|---|---|---:|---:|---:|
| Validation | Full ST-GNN | 7.141 | 10.745 | 0.1315 |
| Validation | No graph | 6.412 | 9.794 | 0.2822 |
| Validation | Same-hour yesterday | 6.498 | 11.269 | 0.0402 |
| Validation | Last value | 7.204 | 11.883 | -0.0430 |
| Test | Full ST-GNN | 6.701 | 8.389 | -0.7135 |
| Test | No graph | 5.054 | 6.480 | 0.1131 |
| Test | Same-hour yesterday | 4.245 | 6.062 | 0.1854 |
| Test | Last value | 5.820 | 7.760 | -0.2241 |

## Per-Station Metrics

Values are masked MAE / RMSE in µg/m³.

| Split | Station ID | Full ST-GNN | No graph |
|---|---|---:|---:|
| Validation | 4791924 | 10.322 / 15.045 | 9.116 / 12.942 |
| Validation | 4814327 | 5.891 / 7.671 | 4.889 / 6.809 |
| Validation | 4837113 | 6.110 / 9.519 | 5.827 / 9.153 |
| Validation | 4932783 | 7.978 / 14.646 | 7.354 / 13.763 |
| Validation | 4985886 | 5.403 / 6.847 | 4.872 / 6.305 |
| Test | 4791924 | 8.919 / 11.907 | 8.438 / 10.891 |
| Test | 4814327 | 6.566 / 7.637 | 3.245 / 4.148 |
| Test | 4837113 | 5.587 / 6.971 | 3.758 / 4.918 |
| Test | 4932783 | 7.071 / 8.797 | 6.257 / 7.859 |
| Test | 4985886 | 5.364 / 6.633 | 3.573 / 4.586 |

## Plots and Data

- MAE by forecast horizon: `results/ablation_mae_by_horizon.png`
- Test MAE by station: `results/ablation_mae_by_station.png`
- Pooled metrics: `results/ablation_comparison_overall.csv`
- Metrics by forecast horizon: `results/ablation_comparison_by_horizon.csv`
- Metrics by station: `results/ablation_comparison_by_station.csv`
- No-graph training history: `results/no_graph/training_history.csv`

## Interpretation

- **Does the graph help?** Not overall: no-graph has lower pooled MAE on validation and test, and wins at every test horizon and all five test stations; full GAT narrowly wins validation horizon 1 only.
- **Where?** On test, no-graph improves MAE at every station, especially stations 4814327, 4837113, and 4985886. It also improves MAE at all 24 test horizons.
- **Why might error fall after hour 7?** It does not fall immediately after hour 7: error generally rises through about hours 16–17, then eases. Diurnal or temporal structure may contribute, but the curve alone cannot establish the cause.

Same-hour-yesterday remains the best pooled test baseline (MAE 4.203 µg/m³). The no-graph model improves substantially over the full graph model but still does not beat yesterday.
