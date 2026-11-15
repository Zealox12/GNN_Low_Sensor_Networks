# Modeling Repository Audit Summary

## Evidence scope

This audit uses the current source, the current on-disk Phase 2 reports/checkpoints, and earlier result files as they existed in Git history. At audit time, the Phase 2 result tree and `results/DECISION_LOG.md` were untracked, while older `docs/` and `results/` outputs were deleted in the worktree; those deleted files were read only from Git history and were not restored. Run configs record a commit and training duration, but generally not a run timestamp. No training or evaluation was run for this audit.

## 1. Chronological Model & Pipeline Modifications

### Version evolution

1. **Legacy ST-GNN baseline code snapshot — 2026-10-11 (`a787b83`; legacy output tables still existed before `af553f4`).** The historical result table compares `full_stgnn`, `no_graph`, same-hour-yesterday, and last-value baselines. The config at `af553f4^` maps the default data directory to Dataset A, but the result table has no run config, so its exact run-to-config association is **NOT LOGGED**. Its validation MAE is recorded for the model and no-graph variant, but it does not record spatial or temporal R². The same CSV contains test rows; it is legacy output and should not be treated as evidence from the later locked-test workflow. Sources: `a787b83`; `config.py` at `af553f4^`; `results/model_metrics_overall.csv` at `af553f4^`.
2. **Dataset variants connected to training — 2026-10-24 (`d4a7da1`, `25be73e`).** The training path gained A/B/C data variants. The builder fits normalization statistics on training data and implements A (identity PM2.5 transform), B (`log1p`), and C (training PM2.5 clipped at Q3+3×IQR then `log1p`). C validation/test targets are not clipped; they use training statistics fitted from the clipped-log training targets. The architecture is otherwise the same across these variants. Sources: commits `d4a7da1`, `25be73e`; `scripts/build_variants.py` at lines 64, 122, 253-264, 422-472.
3. **Optional weather prediction — 2026-10-24 (`fb390f5`).** A weather-prediction LSTM was added. The default remains oracle future weather (ERA5 actuals); the optional mode predicts future temperature and relative humidity from historical weather and adds a weighted weather MSE objective. The present validation outputs include B/C runs in both weather modes, not A/weather-LSTM. Sources: commit `fb390f5`; `config.py` lines 20-22; `src/models/wind_gated_stgnn.py` lines 36-54, 112-127; `src/engine/training.py` lines 47-60; `results/phase2/extra_metrics.csv`.
4. **Controlled Phase 2 runs and ablations — 2026-10-24 (`4181bc0`, `9a18524`).** Phase 2 added seeded shuffled training, saved last checkpoints, and a main/ablation run workflow. The recorded ablations are C/no-graph, C/no temporal attention, C/no future-weather fusion, and C/MSE loss. Main A/B/C runs used seeds 42, 43, and 44; the available output summary shows those seeds for each main variant. Sources: commits `4181bc0`, `9a18524`; `scripts/run_phase2.py` lines 39-45, 98-115, 1159-1208; `results/phase2/summary.md`.
5. **Blind-test workflow and validation reporting — 2026-10-25 to 2026-10-26 (`75c26e0`, `1b9761c`, `ee0541a`, `295b975`, `46528d1`).** The workflow locked test access during development and added masked MAE/RMSE/R² plus validation-only metric reporting. Current Phase 2 run configs identify revision `75c26e062989702b697d4decb461ddd7084d1577`; the extended validation metrics are calculated from saved validation predictions. The figure generator also reads saved training curves and train/validation generalization metrics. Sources: these commits; `src/engine/handoff_dataset.py` lines 23-45; `scripts/report_phase2_extra_metrics.py` lines 236-253, 623-687; `scripts/make_validation_phase2_figures.py` lines 328-353, 502-532; `results/phase2/A/seed_42/config.json`.

The actual calendar dates of the individual training runs are **NOT LOGGED** in their configs. The Phase 2 summary identifies the main-run best epochs, run durations, and validation MAE/RMSE, but not timestamps. The decision log contains UTC timestamps for some run and report entries (`results/DECISION_LOG.md`).

### Active hyperparameters

| Setting | Active Phase 2 value | Evidence |
|---|---:|---|
| Learning rate | `0.001` | `scripts/run_phase2.py` lines 41, 1169-1171; recorded run configs |
| Weight decay | `0.0001` | `scripts/run_phase2.py` lines 43, 950-953; `src/engine/training.py` line 111 |
| Optimizer | AdamW | `src/engine/training.py` line 111 |
| Batch size | `32` (Phase 2 rejects other values) | `scripts/run_phase2.py` lines 40, 1169, 1205-1208 |
| `T_in`, `T_out` | 24, 24 hours | `config.py` lines 17-18; `src/engine/handoff_dataset.py` line 51 |
| Bi-LSTM hidden units | 32 per direction (64 concatenated encoder channels) | `config.py` line 27; `src/models/temporal_seq2seq.py` lines 24-37 |
| GAT attention heads | 2 in each of two GAT layers | `config.py` line 26; `src/models/spatial_gat.py` lines 14-35 |
| GAT hidden/output channels | 16 / 16 | `config.py` lines 24-25 |
| GRU hidden units | 64 | `config.py` line 28 |
| Dropout | 0.1 in the main configuration | `config.py` line 29; `results/phase2/A/seed_42/config.json`; overfit checks in `scripts/train_model.py` use 0.0 |
| Epochs / early stop | 60 requested, patience 10; actual runs stop early (e.g. main A/seed 42 completed 27 epochs, best at 17) | `scripts/run_phase2.py` lines 39-45, 1188; `results/phase2/A/seed_42/config.json` |
| Scheduler | `ReduceLROnPlateau`, mode `min`, factor 0.5, patience `max(1, patience//3)` (3 for Phase 2) | `src/engine/training.py` lines 111-113 |
| Seed | 42 default; main results use 42/43/44 | `config.py` line 20; `results/phase2/summary.md` |
| Gradient clipping | 1.0 | `scripts/run_phase2.py` line 44; `src/engine/training.py` |
| Huber delta | 1.0 | `scripts/run_phase2.py` line 45; `src/engine/losses.py` line 8 |

Phase 2 logs record deterministic cuDNN settings (`deterministic=true`, `benchmark=false`) and a CUDA device. PyTorch deterministic algorithms are recorded as `false`; therefore “seeded” does not mean all operations are guaranteed deterministic. Source: `results/phase2/A/seed_42/config.json`.

### Input tensor and channel order

The history tensor is **`X_history: (B, T_in=24, N=5, F=7)`**. The loader asserts this shape. Related inputs are `Wind_Graphs: (B,24,5,5)`, `Future_Meteo: (B,24,5,2)`, `Y_target: (B,24,5)`, and `Y_mask: (B,24,5)`. Sources: `src/engine/handoff_dataset.py` lines 37-54; `scripts/build_variants.py` lines 429-472.

`F=7`, in order:

1. PM2.5 history, transformed by dataset variant and z-scored using training statistics (A: identity before z-score; B: `log1p` before z-score; C: clipped then `log1p` before z-score for training history; validation/test history uses the un-clipped transform).
2. `temperature_2m`, training-statistic z-score.
3. `relative_humidity_2m`, training-statistic z-score.
4. `wind_speed`, training-statistic z-score.
5. `sin(wind_direction_degrees)`.
6. `cos(wind_direction_degrees)`.
7. Binary `imputed_flag`, set when any historical input channel needed filling.

The builder causally forward-fills available history; values that cannot be causally imputed are set to zero in normalized feature space. The wind-direction sine/cosine channels and binary imputation flag are not z-scored. Future weather is a separate tensor, ordered as temperature then relative humidity, standardized with training statistics. There are **no explicit hour-of-day, day-of-week, month, or other calendar/time-embedding channels** in the seven-channel history tensor; sequence order is provided to the recurrent model. Sources: `scripts/build_variants.py` lines 380-447; `src/engine/handoff_dataset.py` lines 51-76.

## 2. Active Loss Functions

### Earliest experiments

The earliest saved trainer implementation uses masked Huber loss with `delta=1.0` as its default; it also contains a masked-MSE alternative. The legacy `training_history.csv` stores generic `train_loss`/`val_loss` columns rather than naming the criterion in each row. Source: `a787b83` (`src/engine/losses.py`, `src/engine/training.py`); historical `results/training_history.csv` at `af553f4^`.

### Current loss

**“Dataset D” is NOT FOUND**: the active config defines only A, B, and C. For current Dataset C main runs, the criterion is `MaskedHuberLoss(delta=1.0)`. The exact current `forward()` implementation is:

```python
def forward(self, prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    assert prediction.shape == target.shape == mask.shape
    # Sanitize NaNs before the error path; never multiply NaN errors by zero.
    clean_target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    valid = mask.bool()
    point_loss = F.huber_loss(prediction, clean_target, delta=self.delta, reduction="none")
    masked_loss = torch.where(valid, point_loss, torch.zeros_like(point_loss))
    denominator = valid.sum().clamp_min(1).to(dtype=prediction.dtype)
    return masked_loss.sum() / denominator
```

Source: `src/engine/losses.py` lines 15-23; the Phase 2 selection of Huber versus the C `mse_loss` ablation is in `scripts/run_phase2.py` lines 923-924, and criterion construction is in `src/engine/training.py` lines 105-109.

Masked-out node errors are zeroed with `torch.where`; NaN targets are sanitized before error calculation. The loss is divided by the number of valid boolean mask entries. There is **no epsilon**; `clamp_min(1)` prevents division by zero, and an all-masked batch returns zero loss.

### Final prediction math

The model does not add a persistence forecast or residual to its final output. It uses the last standardized PM2.5 history value as the autoregressive decoder's starting input, then the fusion MLP produces the forecast directly:

```python
features = [decoder_features, context_features]
if self.use_future_meteo:
    features.append(self.meteo_projection(future_meteo))
fused = torch.cat(features, dim=-1)
prediction = self.predictor(fused).squeeze(-1)  # (B, T_out, N)
```

The predictor is `Linear(fusion_channels, 64) → GELU → Dropout → Linear(64, 1)`. It returns raw MLP output in the model's target space. There is no `alpha` parameter, learned or fixed. The preceding `last_pm25 = x_history[:, -1, :, 0]` feeds the decoder, but it is not added to the fusion output. Sources: `src/models/wind_gated_stgnn.py` lines 112-126; `src/models/fusion.py` lines 24-48.

## 3. Evaluation Metrics & Calculation Methods

### Numbers printed by validation runs

The current Phase 2 runner prints, for the validation split, **model MAE, model RMSE, and valid-target count**; after the run it prints **best epoch, best validation loss, training seconds, and peak GPU memory**. The epoch loop separately prints train loss, validation loss, learning rate, and (on CUDA) memory fields. It does **not** print validation R², spatial R², temporal R², or nMAE in that final per-run summary; those are written to CSV/report outputs. Sources: `scripts/run_phase2.py` lines 1103-1129; `src/engine/training.py` lines 127-151, 196-211.

The separate legacy `scripts/evaluate_model.py` prints pooled MAE/RMSE/R²/count by split and model; station-macro MAE/RMSE/R²/station count; and per-station MAE/RMSE. Those are different console outputs, not the current Phase 2 runner's final line. Source: `scripts/evaluate_model.py` lines 242-262.

### Mask, inverse transform, and pooled metrics

For Phase 2, the metric mask is `(mask > 0) & isfinite(target)`, rather than a literal `mask == 1` test. The builder writes a float32 binary 0/1 mask, so this selects exactly the valid targets. MAE and RMSE are computed only on those selected entries. `evaluate_split()` inverse-transforms predictions and targets before the metrics are calculated, and checks inverse-transformed valid targets against `Y_target_raw.npy`; the current saved prediction/report fields are in raw `µg/m³`. There is no current `rMAE` metric implementation; the extended report computes **nMAE** instead, `MAE / mean(valid target)` (NaN if the denominator is zero). Sources: `scripts/run_phase2.py` lines 119-142, 368-381; `src/engine/target_transforms.py` lines 14-30; `scripts/build_variants.py` lines 470-472; `src/engine/metrics_extra.py` lines 9-44.

The current extended metric routine is:

```python
selected = valid_values & np.isfinite(target_values)
if np.any(selected & ~np.isfinite(prediction_values)):
    raise ValueError("non-finite prediction found for a valid target")
target_values = target_values[selected]
errors = prediction_values[selected] - target_values
count = int(target_values.size)
if not count:
    return {"n": 0, "mae": float("nan"), "rmse": float("nan"),
            "r2": float("nan"), "nmae": float("nan")}
squared_error = np.square(errors).sum()
target_variance_sum = np.square(target_values - target_values.mean()).sum()
return {
    "n": count,
    "mae": float(np.abs(errors).mean()),
    "rmse": float(np.sqrt(squared_error / count)),
    "r2": float(1.0 - squared_error / target_variance_sum)
          if target_variance_sum > 0 else float("nan"),
    "nmae": float(np.abs(errors).mean() / target_values.mean())
            if target_values.mean() != 0 else float("nan"),
}
```

Source: `src/engine/metrics_extra.py` lines 9-44. The current report reads `prediction_ug_m3`, `target_ug_m3`, and `target_valid` from validation prediction files and filters to validation rows. Source: `scripts/report_phase2_extra_metrics.py` lines 236-268.

### Spatial and temporal R²

- **Spatial R²:** For each `(target timestamp, horizon step)`, compute R² across masked-valid stations. The report writes both minimum-3-station and minimum-4-station versions; zero-variance actuals and pairs below the threshold are excluded. It then reports the median (plus q25/q75) of the usable pair R² values. Phase 2 summary values below use the minimum-3-station definition. Source: `src/engine/metrics_extra.py` lines 90-172; `scripts/report_phase2_extra_metrics.py` lines 111-194.

  ```python
  denominator = sum_actual_squared - np.square(sum_actual) / pair_count
  usable = (pair_count >= minimum_stations) & (denominator > 0)
  r2_values = 1.0 - sum_squared_error[usable] / denominator[usable]
  ```

- **Temporal R²:** For each station, pool its masked-valid forecast rows across all samples and all 24 horizon steps, compute R² over that station's pooled values, then take the **median across stations**. The seed summary then reports the mean and sample SD of the per-seed station-median values. It is not a mean over stations. Source: `scripts/report_phase2_extra_metrics.py` lines 296-330, 409-480; `src/engine/metrics_extra.py` lines 9-44.

  ```python
  station_results = [
      metric_values(
          target,
          prediction,
          valid
          & np.isfinite(prediction)
          & (frame["station_id"].astype(str).to_numpy() == station_id),
      )
      for station_id in sorted(frame["station_id"].astype(str).unique())
  ]
  station_r2 = np.asarray(
      [result["r2"] for result in station_results], dtype=np.float64
  )
  finite_station_r2 = station_r2[np.isfinite(station_r2)]
  for statistic, value in (
      ("median", np.median(finite_station_r2) if finite_station_r2.size else np.nan),
      ("minimum", np.min(finite_station_r2) if finite_station_r2.size else np.nan),
      ("maximum", np.max(finite_station_r2) if finite_station_r2.size else np.nan),
  ):
      rows.append(
          {
              **metadata,
              "method": method,
              "baseline": "",
              "scope": "temporal_station_r2_summary",
              "scope_value": statistic,
              "n": int(finite_station_r2.size),
              "metric": "r2",
              "value": float(value),
          }
      )
  ```

  The source's row also includes empty `"q25"`, `"q75"`, and `"fraction_excluded"` fields; omitted here because they do not affect the R² aggregation.

The legacy pooled R² is computed over all valid sample × horizon × station cells using one overall target mean. It is not equivalent to either spatial pair R² or temporal station R². Source: `scripts/run_phase2.py` lines 119-142; `scripts/evaluate_model.py` lines 150-184.

## 4. Visualizations & Diagnostic Plots

The rows below distinguish active generators from dormant legacy helpers. The current validation figure README calls the corrected files the ones to use; older drafts are preserved. Source: `results/phase2/figures/README.md`; `scripts/make_validation_phase2_figures.py` lines 502-532.

| Script / function | Output path | Diagnostic insight |
|---|---|---|
| `scripts/run_phase2.py` / `write_curves` | `<run output dir>/loss_curves.png` | Train/validation masked-loss trajectory; see convergence and overfit onset. |
| `scripts/make_validation_phase2_figures.py` / `plot_overall_metrics` | `results/phase2/figures/validation_overall_metrics_seed_summary.png` | Seed-mean ± SD overall MAE, RMSE, R² and baseline comparison. |
| Same / `plot_ablation_and_weather` | `results/phase2/figures/validation_ablation_weather_mae_corrected.png` | Validation MAE comparison across main variants, C ablations, and B/C weather-LSTM runs. |
| Same / `plot_horizon_curves` | `results/phase2/figures/validation_horizon_curves_seed_summary.png` | MAE and R² by forecast horizon, including baselines. |
| Same / `plot_validation_timeseries` | `results/phase2/figures/validation_timeseries_all_variants_horizon1_corrected.png` | Horizon-1 forecast versus observed time series for each station; masked targets remain gaps. |
| Same / `plot_loss_curves` | `results/phase2/figures/validation_loss_curves_corrected.png` | Train/validation losses and best epoch for A/B/C, seed 42. |
| Same / `plot_generalization_gap` | `results/phase2/figures/train_validation_generalization_corrected.png` | Best-checkpoint raw masked MAE on train versus validation, seeds 42-44. |
| `scripts/walk_forward_validation.py` / monthly plot | `<output dir>/walk_forward_monthly_mae.png` | Month-by-month walk-forward MAE to expose temporal drift. |
| `scripts/run_final_test.py` / `save_test_figures` | `<locked test output dir>/test_metrics.png` | Locked-test MAE/RMSE/R² comparison across configured methods; generated only by the approved final-test path. |
| Same / `save_test_figures` | `<locked test output dir>/test_timeseries.png` | Locked-test horizon-1 forecasts versus actuals by station; generated only by final-test path. |
| `scripts/evaluate_model.py` / `plot_test_results` (test-only helper; current development loader is test-locked) | `<results dir>/ablation_mae_by_horizon.png` | Test MAE versus horizon for supplied model predictions. |
| Same / `plot_test_results` (test-only helper) | `<results dir>/ablation_mae_by_station.png` | Test MAE by station for full ST-GNN versus no-graph model. |
| `scripts/plot_training_methodology.py` / `main` | `docs/TRAINING_METHODOLOGY.png` | Diagram of data splitting, model, loss, optimizer, and training procedure. |
| `scripts/plot_model_data_flow.py` / `main` | `docs/MODEL_DATA_FLOW.png` | End-to-end data/model flow through weather fusion and prediction. |
| `scripts/plot_gnn_station_diagram.py` / `main` | `docs/GNN_STATION_GNN_DIAGRAM.png` (default; `--output` overrides) | Station positions, hourly graph, and adjacency representation. |
| `scripts/plot_station_geographic_graph.py` / `main` | `docs/STATION_GEOGRAPHIC_GRAPH.png` (default; `--output` overrides) | Geographic station positions and permitted message directions. |
| `scripts/plot_station_wind_graph.py` / `main` | `docs/STATION_WIND_GRAPH.png` (default; `--output` overrides) | Wind-directed station edges and their hourly variation. |
| `scripts/plot_gat_message_flow.py` / `main` | `docs/GAT_MESSAGE_FLOW.png` | Binary graph input, allowed messages, and learned attention weights. |
| `scripts/plot_bilstm_flow.py` / `main` | `docs/BILSTM_WORKING.png` (default; `--output` overrides) | Bi-LSTM input/output shapes and forward/backward hidden-state concatenation. |
| `scripts/plot_temporal_gru_fusion.py` / `main` | `docs/TEMPORAL_GRU_FUSION.png` (default; `--output` overrides) | Temporal attention, GRU decoding, and weather-fusion path. |
| `scripts/plot_forecast_output.py` / `main` | `docs/FORECAST_OUTPUT.png` plus `docs/FORECAST_OUTPUT_TABLE.csv` by default (`--output`/`--csv-output` override) | Example station map and 24-hour forecast, with accompanying plotted values. |

The nine `docs/` defaults above are still referenced by scripts, but their former files are deleted in the current worktree. Sources: the corresponding `scripts/plot_*.py` output/default declarations and `savefig()` calls; e.g. `scripts/plot_training_methodology.py` lines 8, 93; `scripts/plot_forecast_output.py` lines 37-38, 255.

`src/engine/plotting.py` also exposes an optional `plot_node_predictions()` helper that saves to the caller's `out_path` (default `prediction.png`); no current script calls it. It is a reusable plotting utility, not a current pipeline output.

**Stale legacy outputs:** `scripts/make_phase2_figures.py` currently raises immediately with “legacy generator includes test-split figures and is disabled” before its plot calls. Nevertheless, the current on-disk `results/phase2/figures/` contains its older `fig01`-`fig21` outputs, including `fig12_timeseries_test.png` and `fig14_zoom_test.png`. These are not outputs of the current validation-only generator and must not be presented as validation-only. The legacy set covers: overall MAE/RMSE/R²; yesterday-observed subset; station MAE/R²; horizon MAE/RMSE/R²; horizon groups; validation and test time series; validation and test zoom; rolling MAE; prediction-vs-actual scatter; error distribution; loss curves; generalization gap; PM2.5 distribution; and summary dashboard. Sources: `scripts/make_phase2_figures.py` lines 339-1149, 1373-1380; current `results/phase2/figures/` filenames.

## 5. Baseline & Progression Numbers

Current Phase 2 rows below are means across available seeds 42-44. Spatial medians use the report's minimum-3-valid-station threshold and are averaged across the three per-seed medians; temporal values are the mean of per-seed medians across station-level temporal R². MAE is raw `µg/m³`. The current metric report contains main runs, all four C ablations, and B/C weather-LSTM runs. Sources for Phase 2 MAE: `results/phase2/summary.md`, `results/phase2/extra_metrics.csv`; spatial/temporal values: `results/phase2/extra_metrics.csv` (`aggregation=seed_mean`, with the scopes described above). Legacy values are from `results/model_metrics_overall.csv` at `af553f4^`.

| Iteration | Dataset | Key Model Changes | Val MAE (µg/m³) | Val Spatial Median R² | Val Temporal Median R² |
|---|---|---|---:|---:|---:|
| Legacy full ST-GNN (code snapshot `a787b83`; run commit NOT LOGGED) | Default config at `af553f4^` points to A; run association NOT LOGGED | Legacy pooled full graph model; spatial/temporal scopes not recorded. | 7.1219 | NOT LOGGED | NOT LOGGED |
| Legacy no-graph (code snapshot `a787b83`; run commit NOT LOGGED) | Default config at `af553f4^` points to A; run association NOT LOGGED | No-graph comparison; spatial/temporal scopes not recorded. | 6.3956 | NOT LOGGED | NOT LOGGED |
| Phase 2 main — A | A: identity PM2.5 transform + train z-score | Main architecture, oracle future weather. | 5.9184 | 0.4010 | -0.0069 |
| Phase 2 main — B | B: `log1p` PM2.5 + train z-score | Main architecture, oracle future weather. | 5.3745 | 0.4693 | 0.0382 |
| Phase 2 main — C | C: clipped-log train targets/history; validation targets un-clipped | Main architecture, oracle future weather. | 5.3450 | 0.4764 | 0.0539 |
| Phase 2 C — MSE loss | C | Replace masked Huber forecast loss with masked MSE. | 5.3851 | 0.4673 | 0.0348 |
| Phase 2 C — no future weather | C | Remove future-weather fusion. | 5.3473 | 0.4768 | 0.1011 |
| Phase 2 C — no graph | C | Bypass spatial GAT. | 5.0581 | 0.5562 | 0.2323 |
| Phase 2 C — no temporal attention | C | Disable temporal attention. | 5.4038 | 0.4634 | 0.0264 |
| Phase 2 B — weather LSTM | B | Predict future weather instead of using oracle ERA5 weather. | 5.1217 | 0.5383 | 0.1216 |
| Phase 2 C — weather LSTM | C | Predict future weather instead of using oracle ERA5 weather. | 5.0861 | 0.5442 | 0.1269 |

The old full/no-graph MAEs are recorded in the historical pooled `val` table and lack recorded spatial/temporal definitions; do not compare them as if they were the Phase 2 spatial/temporal metrics. Phase 2 summary MAEs above correspond to `validation_model_mae`/the extended report's raw-unit validation metrics.

## Gaps and inconsistencies that weaken ablation tracking

- **Dataset D is absent.** Active variants are A/B/C; the request's Dataset D label cannot be mapped to repository evidence.
- **Legacy versus Phase 2 metrics are not a clean ablation series.** Legacy results use `val`, have a different valid-cell count (125,688 in the historical overall table versus 161,835 in current Phase 2 seed rows), and do not store spatial/temporal R². The old result files also contain test metrics, unlike the current locked-test development workflow.
- **Some summary claims conflict.** `results/phase2/summary.md` says C was chosen from validation MAE, while `results/DECISION_LOG.md` says evidence is recorded and no variant is selected automatically; the later decision-log note says validation results do not change the approved variant. No consistent single selection record was found.
- **Metric names differ.** Current extended reporting provides `nMAE`, not `rMAE`; the current runner's printed summary omits R² even though it is saved to output files.
- **Validation-only wording and artifacts diverge.** The current figure README labels its approved set validation-only, but the folder still contains legacy test-named plot artifacts. The older generator is disabled in current source.
- **Run provenance is incomplete for older experiments.** The old results have no per-run config/commit association in the result table, and spatial/temporal metrics are not logged. The current Phase 2 run configs do retain model settings, seeds, commit hash, checkpoints, and validation prediction files.
- **Date-level run ordering is incomplete.** Current run configs retain duration and best epoch but not actual start/end timestamps; chronology is therefore based on Git commits and report/decision-log evidence, not a complete timestamped run ledger.
