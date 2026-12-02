## Step "mask direction fix" - 2026-11-28 15:56:19 +05:00
- Files changed: `src/models/wind_gated_stgnn.py`, `tests/test_wind_gated_stgnn.py`, `CHANGE_REPORT.md`
- Per file:
  - `WindGatedSTGNN.forward` masking block | changed the mask broadcast to `unsqueeze(-1)` and retained the self-loop reset | zeroes offline source rows under the repository's A[source, target] convention.
  - `WindGatedSTGNNTests.test_offline_source_rows_are_removed_and_self_loops_kept` | added a directed 3-node masking test | checks that an offline sender is removed, a healthy sender remains, and all self-loops are one.
  - Root change report | appended this entry | records this change.
- Already present, not changed: `graph_builder.py` documents A[source, target] and PyG source-to-target edges; the stale-sensor cutoff tests already check outgoing-row removal; the model's self-loop reset was retained.
- Default (no-flag) behavior changed? no.
- Assumptions made or things not done: none.
- Possible risks or things I could not verify: tests were not run, per instruction.

## Step "metrics" - 2026-11-28 16:03:21 +05:00
- Files changed: `src/engine/metrics_extra.py`, `scripts/run_phase2.py`, `src/engine/phase3_pipeline.py`, `CHANGE_REPORT.md`
- Per file:
  - `metrics_extra.py` | added target inversion, Omega mask and horizon helpers, and the requested masked validation summary | centralizes raw-unit validation metrics.
  - `scripts/run_phase2.py` validation path | uses transform/mask helpers and writes `metrics.json` | reports validation metrics on valid target cells and optional evaluation nodes.
  - `phase3_pipeline.py` validation path | uses transform/mask helpers and writes `metrics.json` | applies the same metrics to continuous validation runs.
  - Root change report | appended this entry | records this change.
- Already present, not changed: `metric_values` computed MAE, RMSE, R2, and NMAE; Phase 3 reported valid-cell count and its spatial/temporal R2 summaries; Phase 2 CSV metrics included per-step horizon rows. Neither validation path wrote the requested `metrics.json`.
- Default (no-flag) behavior changed? no; the default transform remains `log1p_zscore` and uses the specified un-clipped `expm1`.
- Assumptions made or things not done: P90 is calculated over valid target cells in Omega; sMAPE is reported as a percentage.
- Possible risks or things I could not verify: tests and numerical parity were not checked, per instruction.

## Step "static graph for D and F" - 2026-11-28 16:00:38 +05:00
- Files changed: `scripts/run_phase2.py`, `src/engine/phase3_pipeline.py`, `CHANGE_REPORT.md`
- Per file:
  - `run()` and `main()` graph-mode validation | expanded static-mode eligibility to A, B, C, D, and F | prevents D/F from being rejected before Phase 3 can run.
  - `run_phase3()` static graph setup and evaluation | builds Gaussian adjacency from station coordinates, enables weighted GAT, passes `static_adj` to training and validation, and isolates static outputs | supports D/F histories with their 7- and 11-channel inputs.
  - Root change report | appended this entry | records this change.
- Already present, not changed: `static_distance_adjacency()` and station-coordinate loading; Phase 2's coordinate-based static graph path; model support for expanding 2D static adjacency across batch/time.
- Default (no-flag) behavior changed? no.
- Assumptions made or things not done: Phase 3 remains oracle-weather only; D/F runs must use `--meteo-mode era5_oracle`. Static mode remains unsupported for E variants.
- Possible risks or things I could not verify: tests were not run, per instruction.

## Step "checkpoint config keys" - 2026-11-28 15:58:40 +05:00
- Files changed: `src/engine/training.py`, `src/models/wind_gated_stgnn.py`, `CHANGE_REPORT.md`
- Per file:
  - `fit()` checkpoint `model_config` | added `use_edge_weights` from `model.spatial`, defaulting to false when absent | preserves graph-layer configuration when rebuilding checkpoints.
  - `WindGatedSTGNN.from_config` | explicitly defaults optional edge-weight, channel-alias, and output-step keys with `.get()` | allows configs lacking these keys to load.
  - Root change report | appended this entry | records this change.
- Already present, not changed: checkpoint config already saved `graph_mode`, `mask_offline_sources`, `split_clocks`, `residual_head`, `num_nodes`, and original `num_clock_channels`; the constructor already stored the original count in `clock_channels_arg`.
- Default (no-flag) behavior changed? no.
- Assumptions made or things not done: none.
- Possible risks or things I could not verify: tests were not run, per instruction.

## Step "run folder, run log, console" - 2026-11-28 16:10:00 +05:00
- Files changed: `src/engine/training.py`, `scripts/run_phase2.py`, `src/engine/phase3_pipeline.py`, `src/models/wind_gated_stgnn.py`, `CHANGE_REPORT.md`
- Per file:
  - `training.py` `observed_source_mask` and `run_epoch` | centralized observed-mask polarity for training and validation | keeps offline-source masks consistent.
  - `run_phase2.py` run-tag and batch-0 contract helpers, validation logging, and final summary | checks source-row masking and clock dimensions, then writes requested run metadata and metrics.
  - `phase3_pipeline.py` `run_phase3` output and completion paths | uses tagged `RESULTS_DIR` folders and writes validation run logs and the requested console summary.
  - `WindGatedSTGNN.forward` optional `debug_capture` | exposes processed adjacency, physical inputs, and temporal inputs for contract checks without changing normal outputs.
  - Root change report | appended this entry | records this change.
- Already present, not changed: coordinate-based static adjacency construction; the `config.json` overwrite guard; validation metric helpers and `metrics.json`; Karachi wind-graph behavior.
- Default (no-flag) behavior changed? yes; Phase 3 output folders are now tagged under `RESULTS_DIR`, with an added run log and completion summary; forecast computation is unchanged.
- Assumptions made or things not done: Phase 3 remains oracle-weather only and requires `--meteo-mode era5_oracle`; no changes were made to Karachi wind graphs.
- Possible risks or things I could not verify: tests and runtime validation were not performed, per instruction; split-clock checks may reject a no-graph ablation because that branch does not feed GAT-plus-clock features to the temporal module.

## Step "3-seed summary and figures" - 2026-11-28 16:20:59 +05:00
- Files changed: `scripts/aggregate_phase3.py`, `src/engine/plotting.py`, `src/engine/phase3_pipeline.py`, `CHANGE_REPORT.md`
- Per file:
  - `aggregate_three_seed_metrics` | summarizes every scalar and nested horizon metric across seeds 42/43/44 with raw mean, sample standard deviation, and two-decimal formatting | writes `summary_3seeds.json` beside the seed folders when their metrics are available.
  - Validation plotting functions | added per-station masked MAE/R2 bars, horizon MAE, and validation-only predicted/observed time series | uses raw values and the supplied Omega-valid mask, saving separate figures for each seed.
  - `run_phase3` completion path | calls the validation figure functions and invokes aggregation only after all three seed directories exist | produces per-seed figures and the completed configuration summary.
  - Root change report | appended this entry | records this change.
- Already present, not changed: Phase 3 validation metrics and predictions are generated from the validation loader; the output path already uses `RESULTS_DIR` with variant, run tag, and meteo mode.
- Default (no-flag) behavior changed? yes; each Phase 3 seed now writes validation figures, and the third completed seed can write `summary_3seeds.json`; training and forecasts are unchanged.
- Assumptions made or things not done: overlapping forecasts for a station and target timestamp are averaged for the time-series figure; no test-split data is loaded or plotted.
- Possible risks or things I could not verify: tests and figure rendering were not run, per instruction.

## Step "weather_lstm for D and F" - 2026-11-28 17:16:56 +05:00
- Files changed: `src/engine/phase3_pipeline.py`, `CHANGE_REPORT.md`
- Per file:
  - `run_phase3` | removed the weather-LSTM rejection for D/F and derives `use_weather_lstm` from `meteo_mode` | selects the in-model predictor for `weather_lstm` while retaining `False` for `era5_oracle`.
  - `run_phase3` model/config setup | writes the selected model flag and weather description | lets `fit()` use its existing weather-loss branch and records the selected mode.
  - `_phase3_metric_rows` and `_write_validation_predictions` | accept and write a mode-specific weather label | avoids marking predictor-based forecasts as oracle weather.
  - Root change report | appended this entry | records this change.
- Already present, not changed: `training.run_epoch` trains the weather predictor with auxiliary MSE against `Future_Meteo`; Phase 3 validation passes `None` when the selected model predicts weather, and the output path includes the `meteo_mode` directory. `WindGatedSTGNN.forward` reads weather from `x_history[..., 1:3]`; `ContinuousWindowDataset.__getitem__` uses the same feature slice for `Future_Meteo`, and `split_clocks` does not replace `x_history`.
- Default (no-flag) behavior changed? yes; D/F now select `weather_lstm` rather than rejecting the parser's default mode. A/B/C and explicit `era5_oracle` behavior are unchanged.
- Assumptions made or things not done: no frozen `weather_lstm_val_preds.npy` integration was added; Phase 2 uses its in-model predictor and auxiliary weather loss.
- Possible risks or things I could not verify: tests and end-to-end D/F training/validation were not run, per instruction.

## Step "tests" - 2026-11-28 16:24:21 +05:00
- Files changed: `tests/test_wind_gated_stgnn.py`, `tests/test_temporal_seq2seq.py`, `tests/test_graph_builder.py`, `CHANGE_REPORT.md`
- Per file:
  - `test_wind_gated_stgnn.py` `test_custom_feature_weather_horizon_and_node_dimensions` | added coverage for 9 input features, 3 weather channels, 7 history steps, 4 nodes, and a 2-step horizon | guards against reintroducing fixed dimension checks.
  - `test_wind_gated_stgnn.py` `test_graph_mode_none_uses_identity_adjacency` and `test_split_clocks_requires_positive_clock_channels` | added identity-adjacency and invalid clock-count cases | covers the requested graph and constructor behavior.
  - `test_temporal_seq2seq.py` `test_encoder_decoder_shapes_and_masked_teacher_forcing` | uses 7 input steps and a 5-step forecast horizon | covers variable history and output lengths.
  - `test_graph_builder.py` `test_weighted_edges_drop_zero_weight_entries` | verifies zero-weight edges are omitted | protects weighted edge conversion behavior.
  - Root change report | appended this entry | records this change.
- Already present, not changed: `test_offline_source_rows_are_removed_and_self_loops_kept` already checks directed source-row masking; the existing 11-channel input test remains.
- Default (no-flag) behavior changed? no, tests only.
- Assumptions made or things not done: no production code was changed.
- Possible risks or things I could not verify: tests were not run, per instruction.

## Step "read-only verification" - 2026-11-28 16:35:10 +05:00
- Files changed: none
- Findings:
  - 1. `ContinuousWindowDataset.__getitem__` in `src/engine/continuous_dataset.py` builds D/F `Future_Meteo` from the following hours of the two weather channels; `phase3_pipeline.run_phase3` passes it as oracle future weather with `use_weather_lstm=False`. `--meteo-mode weather_lstm` sets `use_weather_lstm=True` in `scripts/run_phase2.main`, then D/F are routed to `run_phase3`, which rejects that flag. Phase 2 does not use a frozen `weather_lstm_val_preds.npy` (no such reference exists in the repository): `training.run_epoch` trains the in-model predictor with auxiliary MSE against `Future_Meteo`. Supporting it requires removing the Phase 3 rejection, setting `model_config["use_weather_lstm"]` from the selected mode, and using the existing training weather-loss branch; D/F already provide the future-weather targets.
  - 2. `scripts/run_phase2.run` defaults to `meteo_mode="weather_lstm"`, dynamic graph mode, and seed 42, so `--mode main --variant C` writes to `<PROJECT_ROOT>/results/phase2_weather/C/seed_42`. Yes, that remains the Phase 2 path after the recent test-only edits; it is not the Phase 3 tagged path. The default A/B/C path uses `PROJECT_ROOT / "results"`, not `RESULTS_DIR` (`results_new`).
  - 3. `run_phase2.run` and `phase3_pipeline.run_phase3` both write the result of `metrics_extra.masked_validation_metrics`: `masked_mae`, `masked_rmse`, `nmae`, `smape`, `ioa`, `overall_r2`, `spatial_median_r2`, `temporal_median_r2`, `mae_gt35`, `mae_gtp90`, `per_horizon_mae`, and `valid_cells`. The requested R2, threshold MAEs, and valid-cell count are present in both; `per_horizon_mae` contains 1h/6h/12h/24h when `step_hours=1` and the horizon is long enough.
  - 4. With normal graph use enabled, `WindGatedSTGNN.forward` makes identity adjacency for `graph_mode="none"` but still runs SpatialGAT; split clocks are concatenated to GAT output before the temporal module. `assert_batch0_model_contract` checks both dimensions, so this combination passes. The separate `use_graph=False` no-graph ablation bypasses this path and does not pass the split-clock assertion.
- Things I could not verify: runtime behavior and the existence of any frozen weather prediction file outside this repository; no commands or tests were run.

## Step "phase 2 output paths" - 2026-11-28 (time not captured)
- Files changed: `scripts/run_phase2.py`, `scripts/aggregate_phase3.py`, `scripts/make_phase2_figures.py`, `scripts/make_validation_phase2_figures.py`, `scripts/make_phase3_figures.py`, `scripts/make_phase3_e_figures.py`, `scripts/report_phase2_extra_metrics.py`, `scripts/rescore_c_on_d_mask.py`, `scripts/run_final_test.py`, `scripts/check_device_parity.py`, `scripts/walk_forward_validation.py`, `scripts/evaluate_baselines.py`, `src/engine/phase3_pipeline.py`, `tests/test_phase3_e.py`, `CHANGE_REPORT.md`
- Per file:
  - `run_phase2.py` output setup, decision log, and summary | changed writes to `RESULTS_DIR`; retained the legacy untagged dynamic path layout and added the `run_tag` folder for non-default graph/mask/clock/residual settings | separates runs while keeping default subfolders and the config overwrite guard.
  - `aggregate_phase3.py` aggregate output paths | moved generated summaries under `RESULTS_DIR` while retaining old roots for input reads | keeps aggregation outputs out of the old results directory.
  - `make_phase2_figures.py` figure destinations | directed generated figures to `RESULTS_DIR` | preserves the legacy result root as a read-only input.
  - `make_validation_phase2_figures.py` figure destination | directed generated figures to `RESULTS_DIR` | preserves legacy result roots as read-only inputs.
  - `make_phase3_figures.py` figure destination | directed generated figures to `RESULTS_DIR` | preserves legacy result roots as read-only inputs.
  - `make_phase3_e_figures.py` figure destination | directed generated figures to `RESULTS_DIR` | preserves the legacy result root as a read-only input.
  - `report_phase2_extra_metrics.py` output directory | moved generated CSV and Markdown reports under `RESULTS_DIR` | prevents writes to the old results directory.
  - `rescore_c_on_d_mask.py` output directory | moved the generated identity report under `RESULTS_DIR` | prevents writes to the old results directory.
  - `run_final_test.py` marker and result folder | writes them under `RESULTS_DIR` and still checks the legacy marker read-only | preserves the existing single-run guard without writing to the old root.
  - `check_device_parity.py` default report path | changed its default output to `RESULTS_DIR` | aligns generated reports with the configured root.
  - `walk_forward_validation.py` default output directory | changed it to `RESULTS_DIR` | aligns generated artifacts with the configured root.
  - `evaluate_baselines.py` default output directory | changed it to `RESULTS_DIR` | aligns generated CSVs with the configured root.
  - `phase3_pipeline.py` `_phase3_seed_output_dir` | derives the results folder name from `RESULTS_DIR` | removes its remaining hardcoded old output root.
  - `tests/test_phase3_e.py` output path expectations | updated them to the `results_new` folder name | keeps the path helper test consistent with the new configured root.
  - Root change report | appended this entry | records this path migration.
- Already present, not changed: `RESULTS_DIR` was already defined in `config.py`; active Phase 3 run outputs already used it; the Phase 2 `config.json` overwrite guard was retained; old result paths used only for input reads remain unchanged.
- Default (no-flag) behavior changed? yes; the output root is now `results_new`, while the legacy relative layout (for example `phase2_weather/C/seed_42`) is unchanged. Non-default Phase 2 combinations now have the requested run-tag directory.
- Assumptions made or things not done: retained existing old-results read paths as permitted; user-supplied `--output-root` behavior remains supported for A/B/C.
- Possible risks or things I could not verify: tests and runtime behavior were not checked, per instruction; analysis scripts that read old result folders still require those archived inputs.

## Step "legacy and folder check" - 2026-11-28 17:24:53 +05:00
- Files changed: none
- Findings:
  - 1. For A/B/C with graph mode dynamic and the mask, split-clock, and residual flags off, the Phase 2 data loading, `model_config`, `WindGatedSTGNN` construction, loss selection, `training.fit`/`run_epoch`, and `masked_validation_metrics` paths are unchanged by the output-path edits. The run output moves to `RESULTS_DIR`. Related default path changes: `scripts/run_phase2.run` redirects the run files; `append_decision_log` writes to `RESULTS_DIR/DECISION_LOG.md`; `write_summary` now both scans and writes `RESULTS_DIR/phase2`, so its summary inputs can differ from the prior `PROJECT_ROOT/results/phase2` contents.
  - 2. With no `--output-root`, `scripts/run_phase2.run` writes `era5_oracle` runs to `RESULTS_DIR/phase2/{A|B|C}/seed_<seed>/` and `weather_lstm` runs to `RESULTS_DIR/phase2_weather/{A|B|C}/seed_<seed>/`. The roots differ, so the two meteo modes do not overwrite each other. Main/smoke/ablation modes may add their existing subfolders; non-default graph/mask/clock/residual settings add the run-tag folder before the seed folder.
  - 3. No default Phase 2/Phase 3 result writer found still targets the project-root `results/`; the remaining fixed `results/` references in these scripts are input reads or the read-only legacy marker check. Other fixed writes outside `RESULTS_DIR` remain: `scripts/train_model.main` checkpoints to `CHECKPOINT_DIR` (`artifacts/checkpoints`); `scripts/walk_forward_validation.main` checkpoints to `artifacts/checkpoints_strict/walk_forward`; `scripts/build_variants.main` writes the default `data/processed_v2` dataset; `scripts/apply_stale_sensor_edge_cutoff.main` writes a derived dataset beside its source; and `scripts/predict.main` defaults to `predictions.csv` in the current directory. Plot generators write under `docs/`: `plot_bilstm_flow.main`, `plot_forecast_output.main` (PNG and CSV), `plot_gat_message_flow.main`, `plot_gnn_station_diagram.main`, `plot_model_data_flow.main`, `plot_station_geographic_graph.main`, `plot_station_wind_graph.main`, `plot_temporal_gru_fusion.main`, and `plot_training_methodology.main`. Explicit destination overrides such as `run_phase2 --output-root` and script `--output`, `--output-dir`, or `--checkpoint-dir` options can also target caller-selected paths outside `RESULTS_DIR`. `scripts/predict.main` reads `artifacts/scaler.json`; it does not write it. No `logs/` writer was found in `scripts/` or `src/`; `logs/pipeline.log` is an existing file, not a path written by the inspected code.
- Things I could not verify: runtime behavior and filesystem effects; no commands or tests were run.

## Step "optional scaler_stats and data files" - 2026-11-28 17:39:00 +05:00
- Files changed: `scripts/run_phase2.py`, `src/engine/target_transforms.py`, `src/engine/phase3_pipeline.py`, `tests/test_phase2_metrics.py`, `CHANGE_REPORT.md`
- Per file:
  - `scripts/run_phase2.py` / `_load_phase2_data_settings`, `evaluate_split`, `run` | made scaler stats optional, use legacy metadata statistics and variant-specific inverse transforms when absent, and skip raw-observation baselines if the verified pre-test extract is missing | avoid failing Karachi runs on absent optional files without applying `expm1` to variant A.
  - `src/engine/target_transforms.py` / `target_transform_name` | mapped A to `zscore` and B/C/D/F to `log1p_zscore` | preserve each variant's legacy target transform.
  - `src/engine/phase3_pipeline.py` / `run_phase3` | made scaler stats optional and use metadata or scaler stats for normalization; metadata and eval-node mask remain optional | allow the Phase 3 path to use available legacy metadata or scaler values.
  - `tests/test_phase2_metrics.py` / optional settings tests | added coverage for per-variant metadata fallback, scaler-stat overrides, metadata-free scaler stats, and variant A's identity inverse transform | cover the fallback and transform behavior requested.
  - `CHANGE_REPORT.md` | appended this task entry | record the changes and remaining verification limits.
- Legacy scaler/target-transform source used for A, B, C, D, F: training mean/std come from `metadata.json` or `meta/handoff_info.json` through `load_target_transform`; `scaler_stats.json` overrides them when present. A uses `zscore` (identity after unscaling); B, C, D, and F use `log1p_zscore`. C's validation inversion remains unclipped `expm1`.
- Already present, not changed: Phase 2's `expected_val_cells` fallback of 161835, missing `eval_node_mask.npy` fallback to `None`, and the config overwrite guard, which is after the scaler/metadata read that caused the reported crash. Phase 3's missing eval-node mask fallback was also already present.
- Default (no-flag) behavior changed? Yes—when scaler stats are absent but legacy metadata exists, runs now proceed using the legacy values; missing `stage1_raw_pre_test.csv` skips raw-observation baselines instead of aborting. For runs with the prior files present, the variant-specific transform behavior is preserved.
- Assumptions made or things not done: If both metadata sources and usable scaler statistics are absent, normalization statistics cannot be safely inferred and the code raises an explicit error. The config guard was not moved because it was not written before the scaler/metadata failure point.
- Possible risks or things I could not verify: Tests and runtime behavior were not verified, per instruction. The raw-observation comparison is unavailable when the verified pre-test extract is absent; the raw-baseline helper still raises if called directly without the caller's file-existence guard.

## Step "per-horizon metric indexing fix" - 2026-11-29 11:19:51 +05:00
- Files changed: `src/engine/metrics_extra.py`, `scripts/run_phase2.py`, `src/engine/phase3_pipeline.py`, `CHANGE_REPORT.md`
- Per file:
  - `src/engine/metrics_extra.py` / `masked_validation_metrics` | validate matching target, prediction, and mask shapes with a readable error; apply selected MAE masks to matching slices | reject malformed inputs clearly and avoid indexing full 3-D arrays with a 2-D per-horizon mask.
  - `scripts/run_phase2.py` / Phase 2 validation loop | write validation predictions before calling `masked_validation_metrics` | preserve predictions if metric calculation fails.
  - `src/engine/phase3_pipeline.py` / Phase 3 validation output sequence | write validation predictions before metric calculations | preserve predictions if metric calculation fails.
  - `CHANGE_REPORT.md` | appended this entry | record the requested changes.
- Already present, not changed: Both Phase 2 and Phase 3 save the best checkpoint during training before validation metrics run. Spatial/temporal median R², threshold MAE masks, and `eval_node_mask` handling already use shape-aligned selections.
- Default (no-flag) behavior changed? no
- Assumptions made or things not done: none
- Possible risks or things I could not verify: Runtime behavior and tests were not verified because execution was explicitly prohibited.

## Step "variant C inverse-transform check" - 2026-11-29 16:47:01 +05:00
- Files changed: `scripts/run_phase2.py`, `tests/test_phase2_metrics.py`, `CHANGE_REPORT.md`
- Root cause: `_load_phase2_data_settings` let `scaler_stats.json` overwrite C's metadata mean/std and transform, even though C metadata records the clipped-log training statistics used to build the dataset. `evaluate_split` compares inverse-transformed `Y_target` against `data_dir/<split>/Y_target_raw.npy` where `mask > 0`, using `np.allclose(rtol=1e-5, atol=1e-4)`; `stage1_raw_pre_test.csv` is not used in this check. The checked-in `artifacts/scaler.json` has mean=51.26737043272393 and std=49.74836805882773, but this loader does not read it; active C-folder metadata/scaler values were unavailable in this checkout.
- Per file:
  - `scripts/run_phase2.py` / `_load_phase2_data_settings` | preserve C's metadata statistics and force its `log1p_zscore` transform while retaining scaler overrides for other variants | use the clipped-log train statistics applied to C targets and maintain A/B behavior.
  - `tests/test_phase2_metrics.py` / C target-settings regression test | assert C keeps metadata statistics and uses unclipped `expm1` | cover the C-specific source and inversion behavior.
  - `CHANGE_REPORT.md` | appended this entry | record the fix and verification limits.
- Already present, not changed: `evaluate_split` uses the C data folder's `Y_target_raw.npy` for the comparison; `src/engine/metrics_extra.py` `invert_target` already applies plain `np.expm1` for `log1p_zscore`. The pre-step behavior recorded in the existing report used `load_target_transform` metadata statistics; A and B continue to accept `scaler_stats.json` overrides.
- Default (no-flag) behavior changed? yes; variant C now prefers dataset metadata statistics and its `log1p_zscore` transform over `scaler_stats.json`; A/B behavior is unchanged.
- Assumptions made or things not done: The variant builder's metadata mean/std are authoritative because they are fitted on clipped-log training targets and recorded with the built dataset. No error was added to choose between sources because the builder establishes the metadata source as canonical.
- Possible risks or things I could not verify: Tests and runtime were not run as requested; active C data-folder files were absent, so actual conflicting values could not be inspected. GitHub commit-history retrieval returned 404; the pre-step comparison used the existing change report and current loader/builder sources.

## Step "D/F ground truth check" - 2026-11-30 00:17:49 +05:00
- Files changed: none
- Findings:
  1. **Ground truth for Phase 3 `metrics.json`:** raw PM2.5 from `PM25_raw.npy`, in ug/m3. `src/engine/continuous_dataset.py` / `ContinuousWindowDataset.__init__` line 132 loads `self.target_raw` from `PM25_raw.npy`; `__getitem__` lines 232-234 slices it into `Y_target_raw`. `src/engine/phase3_pipeline.py` / `run_phase3` line 1133 collects `batch["Y_target_raw"]`, line 1145 concatenates it as `target_raw`, and lines 1181-1182 pass it to `masked_validation_metrics`. The corresponding code is `target_parts.append(batch["Y_target_raw"].numpy())` and `metrics_json = masked_validation_metrics(target_raw, prediction_raw, valid, step_hours)`. Prediction is inverse-transformed separately at lines 1142-1144.
  2. **Validation Huber loss target:** `ContinuousWindowDataset.__getitem__` lines 228-230 constructs `Y_target` as a direct slice of `X_features[history_end:target_end, :, 0]`; `ModelInputView.__getitem__` line 317 supplies it to `run_epoch`, where `src/engine/training.py` lines 75 and 118 pass it as `target` to the masked criterion. `fit` evaluates that loss with `val_loader` at lines 199-208; `val_loss` selects the best checkpoint at lines 294-299. Phase 3 window construction applies no clip to validation targets; whether the prebuilt validation `X_features` values were clipped upstream cannot be determined from the tracked code.
  3. **D training targets:** D does not need an on-disk `Y_target.npy` in this Phase 3 path. They are generated per window from future `X_features` channel 0 at `continuous_dataset.py` lines 221-230 and passed by `ModelInputView` line 317.
  4. **Train clip bound on inputs:** Phase 3 loads prebuilt `X_features.npy` at `continuous_dataset.py` line 130 and slices it without applying `pm25_transform.clip_upper`; therefore Phase 3 itself clips neither train nor validation inputs. The tracked `scripts/build_variants.py` clip is guarded to variant C/train at lines 423-424 and writes `X_history`, not the D/F `X_features` consumed here. Whether prebuilt D/F validation features already contain clipped values is not verifiable without inspecting the data.
  5. **D/F inverse-transform statistics:** `phase3_pipeline.py` lines 793-805 loads `metadata.json` (or falls back to `meta/handoff_info.json`) and calls `load_target_transform`. `src/engine/target_transforms.py` lines 58-73 reads mean/std from `pm25.transform` when present, otherwise `pm25_transform`, otherwise `zscore_stats_train_only.pm25`. With no `scaler_stats.json`, those metadata values are used. There is a possible alternate source: `phase3_pipeline.py` lines 806-817 uses `scaler_stats.json` if neither metadata file exists, and lines 819-820 override metadata mean/std if that file is present. No `artifacts/scaler.json` fallback is used by this path.
- Things I could not verify: The actual prebuilt D/F arrays are not inspected or executed, so whether their stored validation `X_features[..., 0]` values were clipped upstream is unknown.

## Step "D/F valid-cell count guard" - 2026-11-30 00:24:46 +05:00
- Files changed: `src/engine/phase3_pipeline.py`, `CHANGE_REPORT.md`
- Per file:
  - `src/engine/phase3_pipeline.py` / `run_phase3`, immediately after `masked_validation_metrics` | raise `ValueError` for D/F when `eval_node_mask` is absent and `valid_cells` differs from 161835 | enforce the expected Karachi validation count with actual and expected values in the message.
  - `CHANGE_REPORT.md` | appended this entry | record the requested guard.
- Already present: `masked_validation_metrics` provides the `valid_cells` count; `eval_node_mask` is loaded before the Phase 3 validation metrics call.
- Default (no-flag) behavior changed? yes; D/F runs without an evaluation-node mask now fail if the validation count is not 161835.
- Assumptions made or things not done: `eval_node_mask is None` means no evaluation-node mask is in use.
- Possible risks or things I could not verify: Tests and runtime were not run as requested.

## Step "Phase 3 checkpoint and output paths" - 2026-11-30 00:31:26 +05:00
- Files changed: none
- Findings:
  1. **Guard ordering:** `src/engine/phase3_pipeline.py` / `run_phase3` sets `variant` at line 704 and assigns `eval_node_mask` at lines 833-838, before the guard at lines 1184-1185.
  2. **Best checkpoint:** D/F runs call `fit` with `checkpoint_path=output_dir / "best.pt"` at `phase3_pipeline.py:1068`. `training.py:294-299` saves it when validation loss improves. Its folder is `<RESULTS_DIR>/phase3/<D|F>/<run_tag>/<meteo_mode>/seed_<seed>`.
  3. **Output folders:** `config.py:35` sets `RESULTS_DIR` to `<PROJECT_ROOT>/results_new`; `phase3_pipeline.py:921-927` constructs the run directory and `scripts/run_phase2.py:246-259` constructs `run_tag`. The exact default-mode path template for each variant is `<PROJECT_ROOT>/results_new/phase3/D/<tag>/era5_oracle/seed_<seed>` and the same with `F`. Replace `<tag>` as follows:
     - `--graph-mode none`: no flags `none`; `--mask-offline-sources` only `none_srcmask`; `--split-clocks` only `none_splitclk`; both `none_srcmask_splitclk`.
     - `--graph-mode static`: no flags `static`; `--mask-offline-sources` only `static_srcmask`; `--split-clocks` only `static_splitclk`; both `static_srcmask_splitclk`.
     - The seed directory is `seed_42`, `seed_43`, or `seed_44`; an explicitly selected `--meteo-mode` replaces `era5_oracle`.
  4. **Static adjacency file:** `run_phase3` constructs an in-memory `static_adj_tensor` at `phase3_pipeline.py:866-871` and passes it to training at line 1077. It does not save `static_adj.npy` in the run directory.
- Things I could not verify: Runtime filesystem contents were not inspected, per instruction.

## Step "D/F validation classical baselines" - 2026-11-30
- Files changed: `scripts/run_classical_baselines.py` (created), `CHANGE_REPORT.md`
- Per file:
  - `scripts/run_classical_baselines.py` | added `--variant D|F|both`, train/validation window preparation, strict/filled t-1 and t-24 persistence, per-station/per-horizon Ridge with chronological alpha holdout, ERA5 and optional weather-LSTM inference, and required output files | implements the requested validation-only baselines; persistence inference timing includes prediction generation.
  - `CHANGE_REPORT.md` | appended this entry | records the work without rewriting prior entries.
- Already present, not changed: `ContinuousWindowDataset`, `masked_validation_metrics`, Phase 3 validation CSV writer, model weather predictor, and checkpoint conventions.
- Default (no-flag) behavior changed? No; this adds a standalone CLI and changes no existing defaults.
- Assumptions made or things not done: Ridge alpha selection uses validation MSE on the final 15% of chronological training windows because the selection metric was unspecified; persistence reports one predictor in `n_models`.
- Possible risks or things I could not verify: No commands or tests were run as instructed; data statistics, the expected validation-cell count, checkpoint availability, and generated outputs were not runtime-verified. No `.npy` files were modified, and the script creates only train and validation datasets.

## Step "D/F results consolidation" - 2026-11-30 01:38:50 +05:00
- Files changed: `scripts/consolidate_results.py` (created), `CHANGE_REPORT.md`
- Per file:
  - `scripts/consolidate_results.py` | collects D/F neural and baseline result artifacts; writes long run, epoch, and mean/sample-SD CSVs; warns on neural seed/valid-cell mismatches; writes masked-MAE, per-horizon, and neural loss figures | consolidates validation metrics and training histories in the requested outputs.
  - `CHANGE_REPORT.md` | appended this entry | records the change without rewriting earlier entries.
- Already present, not changed: `RESULTS_DIR`, Phase 3 and classical `metrics.json`/`run_time.json` formats, neural loss-history outputs, and the existing Matplotlib dependency.
- Default (no-flag) behavior changed? No; this is a standalone consolidation script.
- Assumptions made or things not done: Persistence charts use strict results as the headline and repeat those weather-independent baselines in both weather-mode charts. Per-epoch `seconds` is populated only when the history file records it; it remains blank rather than being estimated when absent. Neural `loss_curves.csv` is accepted when `history.csv` is absent.
- Possible risks or things I could not verify: No commands or tests were run as instructed, so the generated CSVs/figures and actual result-tree completeness were not runtime-verified. The script reads only D/F result artifacts and does not load test-split data.

## Step "classical Ridge audit" - 2026-11-30 14:46:41 +05:00
- Files changed: `CHANGE_REPORT.md`
- Audit scope: read-only review of `scripts/run_classical_baselines.py` and `src/engine/continuous_dataset.py`; no source or test files were changed.
- Ridge fitting and alpha selection:
  - `_run_variant` creates a train `ContinuousWindowDataset` and a validation `ContinuousWindowDataset` at `scripts/run_classical_baselines.py:432-445`, but `_fit_ridge_models` receives only `train_windows` at `:487`.
  - In `_fit_ridge_models`, the training windows are split chronologically into the first 85% and the final 15% at `:175-196`; first-85% observed rows fit each of the four alpha candidates and final-15% observed rows select the lowest-MSE alpha at `:207-217`.
  - The selected alpha then refits a new Ridge model on every observed target row in the full training split at `:227`, including rows used as the alpha holdout.
  - Validation windows are used for Ridge inference and metrics only at `:487-513`; no validation target is used to fit Ridge or select alpha. The weather-LSTM Ridge variant likewise uses train-fitted models and validation-only predicted weather at `:530-546`.
- Ridge feature construction:
  - Each history has `HISTORY_HOURS = 24` and each target has `HORIZON_HOURS = 24` at `src/engine/continuous_dataset.py:14-16`; windows advance with stride 1 at `:16`.
  - `_prepare_windows` computes history indices as `start + 0..23` and target indices as `start + 24..47` at `scripts/run_classical_baselines.py:71-75`.
  - `_feature_matrix` produces 24 history PM2.5 values from `X_features[..., 0]`, 24 history missing flags from `X_features[..., 6]`, all 24 x 5 history weather channels from `X_features[..., 1:6]`, and 2 target-horizon weather channels from `X_features[..., 1:3]` at `:146-166` and `:97-100`.
  - The history PM2.5 channel is channel 0 and the missing mask is channel 6. History weather is channel 1 temperature, 2 relative humidity, 3 wind speed, 4 sin(wind direction), and 5 cos(wind direction). Future weather for horizon h is channels 1-2 (temperature and relative humidity) only. This channel layout is shared by D and F; D has 7 `X_features` channels, while F has 11 and leaves its 4 clock channels (indices 7-10) unused by Ridge.
- Window overlap:
  - The history is `[start, start+24)` and the target is `[start+24, start+48)`; it is contiguous and has no target-hour overlap. Neither target nor first future hour is included in the Ridge history feature block.
- Ridge target and ContinuousWindowDataset alignment:
  - For horizon index h (0-based, so h+1 is the requested hour), Ridge reads `target_z[:, h, station]` from raw targets at `target_indices[:, h, station] = start + 24 + h` at `scripts/run_classical_baselines.py:72-75,106-117,194-195`.
  - Ridge converts observed target raw PM2.5 with `log1p(raw)` and the variant metadata mean/std; it is valid only where `M_mask[target_indices] == 1`.
  - `ContinuousWindowDataset.__getitem__` sets `history_end=start+24`, `target_end=history_end+24`, and reads `Y_target` from `X_features[history_end:target_end, :, 0]` at `src/engine/continuous_dataset.py:221-233`. It therefore uses exactly the same `[start+24+h]` target alignment as Ridge. The Ridge target is separately reconstructed as `log1p(PM25_raw[target_index])-mean / std`, whereas the dataset's `Y_target` channel is the corresponding prepared transform, and both omit the target-hour value from the history block.

## Step "classical Ridge audit correction" - 2026-11-30 14:50:08 +05:00
- Files changed: `CHANGE_REPORT.md`
- Audit scope: read-only line-level review of `scripts/run_classical_baselines.py`, `src/engine/continuous_dataset.py`, D/F metadata, and the change report; no implementation or test files were changed.
- Ridge split and alpha procedure:
  - `_run_variant` creates the train and validation datasets at `scripts/run_classical_baselines.py:432-445`; fitting is called with only `train_windows` at `:487`.
  - `_fit_ridge_models` uses a chronological 85/15 split inside the training split at `:175-196`: the first 85% of observed windows fits each candidate, and the final 15% selects alpha at `:197-217`.
  - After selecting alpha, the final Ridge model is refitted on all observed windows in the training split at `:226-227`.
  - Validation is never passed to `_fit_ridge_models`; it is only used later for predictions and metrics at `:487-513`. The validation-only weather-LSTM prediction path at `:530-546` also fits Ridge only on training windows. Therefore, validation contributes no fitting row and no alpha-selection row.
- Exact Ridge features:
  - The 24-hour history uses `history_indices = starts[:, None] + np.arange(24)` and target indices use `start + 24 + np.arange(24)` at `scripts/run_classical_baselines.py:71-75`.
  - For one station and one horizon, `_feature_matrix` concatenates: 24 channel-0 history PM2.5 values, 24 channel-6 missing flags, 24 rows of channel-1:6 history weather (24 x 5 = 120 values), and 2 horizon-specific future-weather values (channel 1 temperature and channel 2 humidity) at `:146-166`; it reads no other feature channels.
  - Thus each Ridge model receives 170 features per row: 24 PM + 24 mask + 120 history weather + 2 future weather.
  - D has 7 `X_features` channels. Ridge reads channel 0 for PM2.5, channels 1-5 for history weather, channel 6 for missing/real status, and channel 1-2 of the target block for future temperature/humidity. Channels 7-10 do not exist for D.
  - F has 11 `X_features` channels. It reads the same channels 0-6 and future channels 1-2; cyclical channels 7-10 (hour_sin, hour_cos, day_sin, day_cos) are not read by Ridge.
  - Channel 3 is wind speed and channels 4-5 are sin/cos of wind direction in the history weather block, as established by `scripts/build_variants.py:387-448`.
- History/target overlap:
  - The 24-row history is `[start, start+24)` and the 24-row target is `[start+24, start+48)` at `src/engine/continuous_dataset.py:221-225`; they are contiguous and do not overlap. The first target hour is exactly `start+24`, immediately after the final history hour at `start+23`.
- Ridge target definition and dataset alignment:
  - For Ridge 0-based horizon `h`, the script sets `target_z[:, h, station]` from `PM25_raw[start + 24 + h]`, valid only when `M_mask[start + 24 + h] == 1`, then computes `(log1p(raw) - mean) / std` at `scripts/run_classical_baselines.py:106-117` and `:194-195`.
  - The script is explicit about `log1p`; it does not infer or apply a per-variant clip in `_prepare_windows`. D and F metadata both store clip/log1p PM2.5 statistics, so validation targets use the log1p branch; training targets in the Ridge code also omit an explicit clip operation.
  - `ContinuousWindowDataset.__getitem__` reads `X_features[history_end:target_end, :, 0]` with `history_end=start+24` and `target_end=start+48` at `src/engine/continuous_dataset.py:221-233`. It therefore matches Ridge exactly at the index/ordering level: both place horizon `h+1` at `start+24+h`.
  - Value-space alignment is additionally determined by `X_features[...,0]` and metadata: for D/F validation, the script's `log1p(raw)` against metadata mean/std should correspond to the prepared PM2.5 z-target channel, subject to metadata/D/F provenance; the script does not use `X_features[...,0]` itself as the Ridge target.

## Step "report data export" - 2026-11-30 15:01:39 +05:00
- Files changed: `scripts/export_report_data.py` (created), `CHANGE_REPORT.md`
- Per file:
  - `scripts/export_report_data.py` | data-only exporter for old/new validation-result artifacts; discovers A-F run folders, baseline and neural runs, nested ablations/smokes, and old/new run tags; emits inventory, metrics, mean/SD, epoch, runtime, hyperparameter, station, and dataset CSVs plus a text README under `RESULTS_DIR/report_data/`; validates seed counts, valid cells, duplicate keys, and hyperparameter consistency.
  - `CHANGE_REPORT.md` | appended this entry | records the added exporter and its assumptions without rewriting earlier entries.
- Already present, not changed: `results_old/`, `results_new/`, processed data metadata, existing result JSON/CSV formats, and all source/model files. The exporter imports `RESULTS_DIR` and `PROJECT_ROOT` from `config.py`.
- Default (no-flag) behavior changed? No. It is a standalone script with no plotting or result-model writes.
- Assumptions made or things not done:
  - Run folders are identified from result artifacts and their A-F variant path component; variants E_dense/E_sparse are excluded.
  - `metrics.json` is preferred; `metrics.csv` supplies fallback headline/per-horizon/station metrics and the station-median R2 column.
  - `history.csv` is preferred over `loss_curves.csv` for epoch rows.
  - Seeded groups are reported as complete only with metrics plus epoch history; deterministic baselines require metrics.
  - The README distinguishes `temporal_median_r2_metrics_json` (median of horizon-station temporal R2 values) from `temporal_median_r2_station_median_csv` (median of metrics.csv station R2 values).
  - Dataset valid-cell counts load only validation `M_mask.npy`; no test-split array is loaded or exported.
- Possible risks or things not verified:
  - The exporter was not executed, due to the edit-only constraint, so actual CSV schemas and discovery completeness were not runtime-checked.
  - Legacy or malformed result folders may have missing/unnamed config fields; their run_tag/meteo/graph/seed fields can remain `unknown`, `not_applicable`, or `main`.
  - Existing result trees may include duplicate nested smoke/ablation folders; inventory marks duplicates explicitly but cannot merge provenance automatically.

## Step "D/F dynamic wind-cone option" - 2026-12-01 10:06 +05:00
- Files changed: `scripts/build_variants.py`, `src/engine/continuous_dataset.py`, `scripts/run_phase2.py`, `src/engine/phase3_pipeline.py`, `scripts/check_wind_cone_parity.py` (new), `tests/test_build_variants.py`, `CHANGE_REPORT.md`
- Per file:
  - `scripts/build_variants.py` | `reconstruct_wind_graphs` | added optional `half_angle_deg=45.0` and retained the inclusive threshold, graph orientation, and self-loops.
  - `src/engine/continuous_dataset.py` | `wind_uv_to_graphs`, `wind_features_to_graphs`, `ContinuousWindowDataset` | added angle forwarding; supports D reconstruction from X feature direction sin/cos and F reconstruction from Wind_UV for explicit angles. `None` retains the existing D stored-graph/F default rebuild paths.
  - `scripts/run_phase2.py` | `experiment_run_tag`, `run`, CLI parser | added `--wind-cone` choices 45/90/135, validates non-default use for D/F with dynamic mode, and adds cone suffixes only for non-default angles.
  - `src/engine/phase3_pipeline.py` | `run_phase3` | validates and forwards the angle to train/validation datasets; maps 45 to `None` and adds non-default cone tags without changing the overwrite guard.
  - `scripts/check_wind_cone_parity.py` | new read-only parity utility | compares D train/validation stored graphs with graphs rebuilt from `X_features[..., 4:6]` at 45°, and prints mismatch fraction plus mean edges per step at 45°, 90°, and 135°.
  - `tests/test_build_variants.py` | wind-cone angle test | checks explicit 45° matches the default and edge sets are nested across 45°/90°/135°.
  - `CHANGE_REPORT.md` | this entry | records implementation, defaults, and verification limits.
- Already present: D's builder creates `Wind_Graphs.npy` from `pivoted["wind_dir"]` (`scripts/build_variants.py`); `X_features` channels 4-5 store sine/cosine of direction FROM. F stores `Wind_UV.npy` and reconstructs its graph from east/north u/v.
- Default (no-flag) behavior changed? No. A/B/C are unaffected; for D/F a CLI default of 45 maps to `None`, retaining D's stored graph loading, F's 45° rebuild, and existing run tags.
- Assumptions: Non-default angles are only supported with `--graph-mode dynamic` and variants D/F. Parity mismatch fraction is calculated over all adjacency entries (including self-loop entries); reported edge counts include self-loops. The D reconstruction source is `X_features[..., 4:6]`, derived from the builder's wind-direction history.
- Risks: No tests or parity utility were run. The original D graph uses raw `pivoted["wind_dir"]`, while X feature channels are derived from causally filled history; imputed wind-direction times may therefore be reported as parity mismatches.
