# CHANGE_REPORT_E - Dataset E (KnowAir, Beijing) only

## Step "E inventory" - 2026-12-01 09:10
- Files changed: CHANGE_REPORT_E.md only
- Findings:
  1. Shared APIs:
     - `fit`, `run_epoch`, `observed_source_mask`, `persistence_anchor_from_history`, and `seed_everything` are in [src/engine/training.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/training.py). `run_epoch` is shape-generic for arbitrary batch, `T_in`, `T_out`, and `N` (`:75-139`); `fit` accepts `prediction_horizon` and forwards it to checkpoint metadata, but callers should pass a model whose `out_steps` matches the data (`:145-160, 188-205, 250-280`). `fit` does not itself derive `T_in` or `T_out`.
     - `MaskedHuberLoss` and `MaskedMSELoss` in [src/engine/losses.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/losses.py:4-30) are shape-generic and average over `mask.bool()` entries; they can receive arbitrary `(B,T_out,N)` masks.
     - `masked_validation_metrics`, `apply_eval_masks`, `invert_target`, and `get_horizon_indices` are in [src/engine/metrics_extra.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/metrics_extra.py:1-33,46-180). The first three mask/shape helpers are reusable. `get_horizon_indices` is not arbitrary-horizon: it hardcodes horizon labels 1, 3, 6, 12, and 24 (`:36-43`).
     - `WindGatedSTGNN` is largely N/T/T_out/F-generic: arbitrary `N`, `T_in`, `T_out`, and `in_features` are accepted by constructor/forward and asserted against model dimensions (`src/models/wind_gated_stgnn.py:19-62,126-151,204-224`). `TemporalSeq2Seq` accepts `T_in` dynamically and constructor `horizon` (`src/models/temporal_seq2seq.py:6-18,50-69`). `SpatialGAT` supports arbitrary flat `(B*T*N,F)` and square N graphs (`src/models/spatial_gat.py:32-71`). `ForecastFusionHead` supports arbitrary B/T_out/N and configurable `meteo_channels` (`src/models/fusion.py:5-43`). The edge-index builders `adjacency_to_edge_index`, `batched_adjacency_to_edge_index`, and `batched_weighted_adjacency_to_edge_index` in [src/engine/graph_builder.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/graph_builder.py:5-93) are generic for arbitrary square N and arbitrary graph counts.
     - Caveat: `WeatherPredictionLSTM` can be constructed with configurable `input_channels` and `horizon`, but its `forward` currently asserts exactly 2 channels (`src/models/weather_prediction_lstm.py:6-32`). `WindGatedSTGNN` always reads weather as `x_history[...,1:3]` and passes that pair to weather prediction (`src/models/wind_gated_stgnn.py:217-218`), so neither is arbitrary-channel unchanged. `WindGatedSTGNN` also hardcodes PM2.5 as channel 0 for residual/decoder initialization (`:213-214,220`).
  2. Hardcoded/shared assumptions:
     - PM2.5/channel 0 appears in [src/models/wind_gated_stgnn.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/models/wind_gated_stgnn.py:213-214) and [src/engine/training.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/training.py:24-27). [src/engine/continuous_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/continuous_dataset.py:225-233) reads target/channel 0, future weather from 1:3, and [src/engine/handoff_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/handoff_dataset.py:62-66) asserts the old shape.
     - Missing-mask channel 6 and missing polarity are fixed in training (`src/engine/training.py:49-53,88-102`), the Karachi dataset/static graph (`src/engine/handoff_dataset.py:85-94`), the continuous dataset (`src/engine/continuous_dataset.py:78-81`), and Phase 3 calls (`src/engine/phase3_pipeline.py:1075-1075,1112-1123`). `observed_source_mask` interprets `mask_is_missing=True` as observed=`1-mask`, but target masks are direct observed masks.
     - Five nodes are asserted by config, HandoffDataset, and Karachi coordinate loaders: [config.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/config.py:23-30), [src/engine/handoff_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/handoff_dataset.py:62-66), [src/engine/continuous_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/continuous_dataset.py:17-18,275-299).
     - 24 history/24 horizon are constants in [src/engine/continuous_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/continuous_dataset.py:14-16,221-259), [src/engine/handoff_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/handoff_dataset.py:62-66), [src/engine/phase3_pipeline.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/phase3_pipeline.py:63-64), and residual anchor/source-step logic hardcodes `source_steps -24` in [src/engine/training.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/training.py:18-27).
     - Exactly 2 future/history weather channels are assumed by continuous future-meteo slicing [src/engine/continuous_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/continuous_dataset.py:225-227), Handoff future shape [src/engine/handoff_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/handoff_dataset.py:65-66), and `WeatherPredictionLSTM`/the WindGated 1:3 weather pair [src/models/weather_prediction_lstm.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/models/weather_prediction_lstm.py:17-32) and [src/models/wind_gated_stgnn.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/models/wind_gated_stgnn.py:217-218).
     - `step_hours=1` is read as dataset metadata or defaulted in [src/engine/phase3_pipeline.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/phase3_pipeline.py:830-832); metrics horizon reporting also hardcodes h=1,3,6,12,24 in [src/engine/metrics_extra.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/metrics_extra.py:36-43). `gt35` is a Karachi/PM2.5-specific threshold at [src/engine/metrics_extra.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/metrics_extra.py:113).
     - 161835 is a Karachi validation-cell expectation in [src/engine/phase3_pipeline.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/phase3_pipeline.py:1184-1190), and also appears in scripts/run_phase2.py metadata fallback and D/F checks (`:1221-1227,1411-1414,1547-1552`).
     - Station-coordinate loading uses `stations_selected.csv` and sorted `node_id`/`latitude`/`longitude`: [src/engine/continuous_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/continuous_dataset.py:18-36), [src/engine/handoff_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/handoff_dataset.py:53-55), and [src/engine/phase3_pipeline.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/phase3_pipeline.py:151-160).
     - Karachi filenames/formats include `X_features.npy`, `M_mask.npy`, `PM25_raw.npy`, `X_history.npy`, `Y_target.npy`, `Y_mask.npy`, `Wind_Graphs.npy`, `Wind_UV.npy`, `stations_selected.csv`, and split directories in [src/engine/continuous_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/continuous_dataset.py:130-175) and [src/engine/handoff_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/handoff_dataset.py:45-56). `config.py` maps only Karachi/D/F plus existing E folders by names (`config.py:5-30`).
  3. Masks and evaluation:
     - `run_epoch` receives a target `mask` from the dataloader. `MaskedHuberLoss`/`MaskedMSELoss` average only points whose mask is true, so training naturally excludes unobserved `(B,T_out,N)` cells, including all excluded nodes; cells for observed nodes remain included (`src/engine/losses.py:4-30`, `src/engine/training.py:75-139`). It does not average node count separately: a batch with 5/34 observed nodes uses only those 5 x horizon points plus no others.
     - `m_hist` is separate from the target mask. `run_epoch` only asks for it when `model.mask_offline_sources` is true and constructs it from `x[...,mask_channel_index]` (`src/engine/training.py:84-102`). For a dataset with no mask channel, set `mask_offline_sources=False` and pass `mask_channel_index=None`/omit it; disabling residual/static dependencies also avoids any mask-channel requirement. If offline-source masking is desired, the custom E dataloader must supply a separate history availability tensor through `m_hist` and adapt the channel/polarity inputs.
     - `apply_eval_masks(m_target, eval_node_mask)` masks target cells by a node boolean vector matching `mask.shape[2]` (`src/engine/metrics_extra.py:23-33`). Phase 3 loads `eval_node_mask.npy`, applies it before metrics and baselines (`src/engine/phase3_pipeline.py:833-838,1146-1152`), and only bypasses the 161835 D/F check when this mask is present (`:1184-1190`). `masked_validation_metrics` itself accepts only `valid` and calls `apply_eval_masks(valid,None)`, so `run_e.py` must apply `eval_node_mask` first or add the same external masking step before calling it (`src/engine/metrics_extra.py:46-55`).
  4. Wind direction:
     - Karachi `reconstruct_wind_graphs` explicitly expects a meteorological direction FROM (`scripts/build_variants.py:156-175`): it converts FROM to TO with `+180`, compares station-source bearings to that TO direction within ±45 degrees, and adds self-loops (`A[source,target]`). [src/engine/continuous_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/continuous_dataset.py:38-61) is the ERA5-style u/v adapter: for east-positive `u`, north-positive `v`, it computes `direction_toward=atan2(u,v)`, converts to FROM with `+180`, and calls `reconstruct_wind_graphs`. For ERA5 u/v (TO convention), use `wind_uv_to_graphs(u_v, coordinates)` unchanged; do not pass u/v values as FROM to `reconstruct_wind_graphs`. If only a TO-direction angle is available, first convert it to FROM with `FROM=(TO+180)%360`, then call `reconstruct_wind_graphs`.
  5. Phase 3 per-run outputs:
     - `fit`/Phase 3 writes `best.pt` and `last.pt`; `config.json`, `metrics.json`, `metrics.csv`, `loss_curves.csv`, `loss_curves.png`, `validation_predictions.csv`, and `run_log.json` are written by [src/engine/phase3_pipeline.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/phase3_pipeline.py:1068-1075,1155-1192,1239-1255) and [src/engine/training.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/training.py:250-303).
     - Loss PNG and metrics CSV are emitted by `_write_phase3_outputs` (`src/engine/phase3_pipeline.py:532-602`). The loss CSV is in the run dir and includes train/validation losses. [src/engine/phase3_pipeline.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/phase3_pipeline.py:1259-1263) also writes parent `figures/` outputs: `validation_station_masked_mae_r2_seed_<seed>.png`, `validation_horizon_mae_seed_<seed>.png`, and `validation_predicted_vs_observed_seed_<seed>.png`, defined in [src/engine/plotting.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/plotting.py:50-226). The Phase 3 3-seed aggregation may additionally add `summary_3seeds.json` under the variant/tag/meteo parent.
  6. Existing E references:
     - `src/target_transforms.py` equivalent is [src/engine/target_transforms.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/target_transforms.py:11-24,40-75), mapping `KDD_Dense`/`KDD_Sparse` and log1p-zscore transforms and inverse transforms. [src/engine/continuous_dataset.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/continuous_dataset.py:113-115) explicitly admits `E_dense/E_sparse`.
     - [src/engine/phase3_pipeline.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/src/engine/phase3_pipeline.py:138-147,258-271,727-763,839-879,1005-1010) contains E output naming, E graph audit, E variant dispatch, no-weather-LSTM/static limitations, and model/channel mapping.
     - [scripts/run_phase2.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/scripts/run_phase2.py:1187-1199,1689-1692,1743-1755) routes E to Phase 3, allows the CLI variants, fixes static mode exclusions, and limits E ablation to `no_graph`.
     - [scripts/aggregate_phase3.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/scripts/aggregate_phase3.py:287-320,582-600) has E_dense/E_sparse aggregation and the Beijing E title; it expects `results/phase3_e`, not merely `results_new`.
     - [tests/test_phase3_e.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/tests/test_phase3_e.py:38-82,90-93,195-219) tests arbitrary 34/5 station counts, E output dirs, inverse transform, and no_graph aggregation.
     - [config.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/config.py:11-12,20-21,29-30) maps `E_dense`/`E_sparse` to `KDD_Dense`/`KDD_Sparse`, 7 channels, and 34/5 nodes.
     - “KnowAir”/“Beijing” names are mostly descriptive, not structural: [scripts/aggregate_phase3.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/scripts/aggregate_phase3.py:600) says Beijing; [diag_e_beijing.py](F:/Habib/Semester%207/Deep%20Learning/GNN_Low_Sensor_Networks/diag_e_beijing.py:5-28) is the only tagged root diagnostic and reads the Beijing parquet directly. No separate `knowair` package/name was found in the requested src/scripts/tests/config locations.
- Shared Karachi files touched? none
- Default (no-flag) behavior of Karachi A-F changed? no
- Things I could not verify: The exact data_e runner layout and any future custom E channel conventions were not present in shared code; runtime behavior was not executed. The existing E implementation also appears partially tied to Karachi phase3 filenames and 24/2/6 assumptions, so callability is conditional until run_e.py supplies matching tensors and mask semantics.

## Step "E skeleton" - 2026-12-01 09:13
- Files changed: `config.py`, `src/data_e/__init__.py`, `scripts/data_e/__init__.py`, `tests/data_e/__init__.py`, `docs/data_e/__init__.py`, `data_e/built/.gitkeep`, `results_data_e/.gitkeep`, `CHANGE_REPORT_E.md`
- Per file:
  - `config.py` | added only `DATA_E_DIR`, `DATA_E_BUILT_DIR`, and `RESULTS_DIR_E` alongside existing constants | establishes relative paths for the separate Dataset E skeleton without replacing or changing existing constants.
  - `src/data_e/__init__.py` | created the Dataset E source package marker | provides a namespace for future Dataset E implementation.
  - `scripts/data_e/__init__.py` | created the Dataset E scripts package marker | provides a namespace for future Dataset E runner scripts.
  - `tests/data_e/__init__.py` | created the Dataset E tests package marker | provides a namespace for future Dataset E tests.
  - `docs/data_e/__init__.py` | created the Dataset E documentation package marker | provides a namespace for future Dataset E documentation.
  - `data_e/built/.gitkeep` | created an empty tracked placeholder | reserves `data_e/built/` for future built Dataset E artifacts.
  - `results_data_e/.gitkeep` | created an empty tracked placeholder | reserves `results_data_e/` for future Dataset E results.
  - `CHANGE_REPORT_E.md` | appended this entry | records exactly the skeleton files and config constants added.
- Shared Karachi files touched? none; `config.py` is shared but the existing constants and values were not changed.
- Default (no-flag) behavior of Karachi A-F changed? no
- Already present, not changed: existing Dataset E data under `data_e/`, all Karachi `data/`, `results_old/`, `results_new/`, scripts, and source/model implementations.
- Assumptions made or things not done: The three config constants are relative string paths exactly as requested. No implementation code or generated Dataset E artifacts were added.
- Possible risks or things I could not verify: Runtime/packaging behavior was not executed. It was not verified that future tooling expects string paths versus `Path` objects for these constants.

## Step "KnowAir builder" - 2026-12-01 09:14
- Files changed: `src/data_e/knowair_graphs.py`, `scripts/data_e/build_knowair.py`, `tests/data_e/test_knowair_graphs.py`, `CHANGE_REPORT_E.md`
- Per file:
  - `src/data_e/knowair_graphs.py` | added Haversine distance/bearing, static Gaussian adjacency, 45/90-degree ERA5 east/north wind cones, window-start, and split-boundary helper functions | provides importable Dataset E graph and window primitives independently of Karachi code.
  - `scripts/data_e/build_knowair.py` | added read-only KnowAir input loading, train-pooled cross-channel z-scoring, train/val/test continuous-array export, 184-node graphs, metadata/scaler/report generation, and overwrite refusal | creates the two separate cone variants with no windowed graph copies.
  - `tests/data_e/test_knowair_graphs.py` | added east-wind sign, cone/distance/self-loop, symmetric static graph, and tiny split-boundary unit tests | documents the requested KnowAir graph and split invariants without running them.
  - `CHANGE_REPORT_E.md` | appended this entry | records the actual new builder, helper, test, and storage choice.
- Storage choice for windows/graphs: continuous per-split arrays are stored as `X_features.npy`, `F_meteo.npy`, `PM25_raw.npy`, `M_mask.npy`, `Y_mask.npy`, `timestamps.npy`, and `sample_start_indices.npy`; graphs are stored once per time step as `Wind_Graphs.npy` under each split, with no windowed graph or windowed history/target copies.
- Shared Karachi files touched? none
- Default (no-flag) behavior of Karachi A-F changed? no
- Already present, not changed: `config.py`, existing Karachi source/scripts/tests/data/results, existing Beijing/KnowAir external inputs, and the Dataset E package skeleton.
- Assumptions made or things not done:
  - Window stride is 1, T_in = 8, T_out = 8, and the primary `split` column is used; `none` steps are excluded.
  - PM2.5 is `KnowAir.npy[...,17]`, reordered to X channel 0; meteorology channels 0..16 follow in the original order.
  - PM2.5 target and meteorology channels are all z-scored with train-pooled mean/std. Inverse data is stored by `scaler_stats.json` and is pure z*std+mean.
  - The test suite is written but was not executed.
- Possible risks or things I could not verify:
  - The builder was not executed, so actual split sizes, exact scaler cross-check differences, edge counts, and static sigma/density were not runtime-verified.
  - The script refuses output when either target cone folder already exists, so one existing folder prevents any partial build.

## Step "KnowAir timestamp fix" - 2026-12-01 09:27
- Files changed: `scripts/data_e/build_knowair.py`, `CHANGE_REPORT_E.md`
- Per file:
  - `scripts/data_e/build_knowair.py` | `build_cone_output` timestamp conversion | changed the UTC-aware pandas timestamp series to UTC-aware parsing, remove timezone localization, and store naive UTC `datetime64[ns]` values in `timestamps.npy`.
- Shared Karachi files touched? none
- Default (no-flag) behavior of Karachi A-F changed? no
- Already present, not changed: all graph, split, scaler, window, and output logic outside the timestamp conversion.
- Assumptions or not done: No runtime execution or test run was performed.
- Risks or unverified: The conversion itself was not runtime-tested; the same split-lookup timestamp column now uses the updated UTC-aware/naive-UTC path.

## Step "KnowAir static test fix" - 2026-12-01 09:35
- Files changed: `tests/data_e/test_knowair_graphs.py`, `CHANGE_REPORT_E.md`
- Per file:
  - `tests/data_e/test_knowair_graphs.py` | `KnowAirGraphTests.test_static_graph_is_symmetric_and_cuts_off_at_300_km` | replaced the three-point toy with four points that have two distinct cutoff-distance values, and asserts symmetry, diagonal self-loops, zero beyond-cutoff entries, and positive-but-less-than-one within-cutoff entries.
- Shared Karachi files touched? none
- Default (no-flag) behavior of Karachi A-F changed? no
- Already present, not changed: `src/data_e/knowair_graphs.py` and all other production or test files.
- Assumptions or not done: The test was edited but not executed.
- Risks or unverified: Runtime pass/fail of the updated toy coordinates was not verified.

## Step "E-4 loader and runner"
- Files changed: `src/data_e/dataset_e.py`, `scripts/data_e/run_e.py`, `tests/data_e/test_dataset_e.py`, `CHANGE_REPORT_E.md`
- Per file:
  - `src/data_e/dataset_e.py` | `WindowedEDataset` | loads split-local continuous arrays with read-only memory maps, slices history/target/weather/graph windows on demand, exposes raw target windows for evaluation, aliases `val` to `validation` when needed, and refuses test access unless `allow_test=True`.
  - `scripts/data_e/run_e.py` | CLI, training, validation, reporting, and output helpers | adds the E-only graph-mode/data-loader setup, `fit` call, validation-only inverse check and evaluation, prediction and metrics outputs, timestamped training progress, run metadata, and loss plot.
  - `tests/data_e/test_dataset_e.py` | `WindowedEDatasetTests` | adds synthetic checks for window shapes/alignment, history graph slices, raw target extraction, and explicit test-split protection.
  - `CHANGE_REPORT_E.md` | this E-4 entry | records this task's file changes and validation limitations.
- Shared Karachi files touched? none
- Default (no-flag) behavior of Karachi A-F changed? no
- Already present, not changed: shared `fit`, `run_epoch`, `masked_validation_metrics`, `apply_eval_masks`, `WindGatedSTGNN`, `phase3_pipeline.py`, and the KnowAir builder. The model's `x_history[..., 1:3]` read is only used when its weather predictor is enabled; this runner sets `use_weather_lstm=False`, and its fusion head accepts the configured 17 meteo channels.
- Assumptions or not done: Normal runs default to 50 epochs; `--smoke` uses 2 epochs and at most 4 train/validation batches per epoch. The runner loads train and validation only and does not open the test split. The requested test was written but not run.
- Risks or unverified: No commands or tests were run as instructed. The runner's compatibility with installed dependency versions, the actual built KnowAir metadata/scaler values, end-to-end training, metrics, and output artifacts remain unverified.

## Step "Optional batch progress" - 2026-12-01 09:42
- Files changed: `src/engine/training.py`, `scripts/data_e/run_e.py`, `tests/data_e/test_training_progress.py`, `CHANGE_REPORT_E.md`
- Per file:
  - `src/engine/training.py` | `run_epoch`, `fit` | appended optional `progress_every` controls and epoch context; enabled progress reports phase, epoch when supplied, batch count, running mean loss, elapsed time, and ETA; `fit` forwards the option to both passes.
  - `scripts/data_e/run_e.py` | CLI and `_FitOutput` | added `--progress-every` (default 10), passed it to `fit`, and routes shared progress lines through timestamped output.
  - `tests/data_e/test_training_progress.py` | `RunEpochProgressTests.test_progress_is_opt_in_and_does_not_change_returned_loss` | checks silent `None` mode, identical returned loss, and progress output when enabled.
  - `CHANGE_REPORT_E.md` | this entry | records this task's file changes and validation limitations.
- Shared Karachi files touched? `src/engine/training.py` only; additive optional parameters and opt-in progress code.
- Default behavior of Karachi A-F changed? no
- Already present, not changed: `scripts/run_phase2.py`, `src/engine/phase3_pipeline.py`, and existing Karachi call sites; they do not pass `progress_every`.
- Assumptions or not done: `progress_every` is a percentage interval from 1 through 100; `None` disables progress. The test was added but not run.
- Risks or unverified: No commands or tests were run as instructed. Runtime output formatting and the unchanged behavior claim were not verified by execution.

## Step "E runner stdout recursion fix" - 2026-12-01 09:46
- Files changed: `scripts/data_e/run_e.py`, `CHANGE_REPORT_E.md`
- Per file:
  - `scripts/data_e/run_e.py` | `_log`, `_FitOutput.write`, `_FitOutput.flush`, fit stdout redirection | captures and writes to the original real stdout, adds a re-entrancy fallback, ignores empty lines, retains partial lines until newline/flush, and restores `sys.stdout` in `finally` to prevent recursive logging.
  - `CHANGE_REPORT_E.md` | this entry | records this fix and its validation limitations.
- Shared Karachi files touched? none
- Default behavior of Karachi A-F changed? no
- Already present, not changed: `src/engine/training.py`, Karachi scripts, and other Dataset E files.
- Assumptions or not done: `_REAL_STDOUT` captures `sys.__stdout__` at module import. No output behavior beyond the recursion fix was intentionally changed.
- Risks or unverified: No commands or tests were run as instructed; the stdout redirection fix remains unverified at runtime.

## Step "KnowAir persistence baselines" - 2026-12-01 10:17 +05:00
- Files changed: `scripts/data_e/run_persistence_e.py` (new), `CHANGE_REPORT_E.md`
- Per file:
  - `scripts/data_e/run_persistence_e.py` | CLI, validation data loading, baseline evaluation, and output helpers | adds `persistence_t1` and `persistence_t24` for one or both KnowAir datasets; reads only the validation arrays, applies `eval_node_mask` before shared metrics, checks `valid_cells` against metadata, reports timestamped summaries, and refuses pre-existing output folders.
  - `CHANGE_REPORT_E.md` | this entry | records this E-only addition and validation limitations.
- Shared Karachi files touched? none
- Already present, not changed: `src/engine/metrics_extra.py` metric helpers, KnowAir built data, model/training code, and all Karachi A-F files.
- Default behavior of Karachi A-F changed? no
- Assumptions: The builder's `validation` directory is accepted as an alias when `val` is absent; the script never loads the test split. Runtime seconds are recorded as `{"seconds": ...}` per baseline.
- Risks: No commands or tests were run as instructed. Dataset metadata, validation arrays, output schemas, and metric results remain unverified.

## Step "KnowAir Ridge baseline" - 2026-12-01 10:20 +05:00
- Files changed: `scripts/data_e/run_ridge_e.py` (new), `CHANGE_REPORT_E.md`
- Per file:
  - `scripts/data_e/run_ridge_e.py` | CLI, split loading, feature assembly, fitting, validation, and output helpers | adds one Ridge model per station and horizon; selects alpha using the chronological tail of training windows, refits on observed training targets, checks validation inverse scaling, applies the eval-node mask before metrics, and writes predictions/metrics/alpha/timing outputs.
  - `CHANGE_REPORT_E.md` | this entry | records this E-only addition and verification limits.
- Shared Karachi files touched? none
- Default behavior of Karachi A-F changed? no
- Already present, not changed: `metrics_extra` evaluation helpers, KnowAir data/build artifacts, model/training code, and all Karachi A-F files.
- Assumptions or not done: `val` is preferred, with the builder's `validation` directory accepted as a fallback. The last 15% of the ordered train-window list is held out for alpha selection; training-window targets are then refit over all observed rows. The script does not read the test split and does not use expm1.
- Risks or unverified: No commands or tests were run as instructed. sklearn availability, the built data/scaler values, feature shapes at runtime, metrics, and generated outputs remain unverified.

## Step "Beijing builder amendment" - 2026-12-01 10:30 +05:00
- Files changed: `scripts/data_e/build_beijing.py` (new), `src/data_e/beijing_build.py`, `tests/data_e/test_beijing_build.py` (new), `CHANGE_REPORT_E.md`
- Per file:
  - `src/data_e/beijing_build.py` | scaler computation, split-array masks, metadata, cross-variant checks, and output reporting | makes observed target cells primary, records dense-graded masks separately, uses finite observed train `pm25_raw` for PM2.5 scaling, and asserts both validation counts match across variants.
  - `scripts/data_e/build_beijing.py` | CLI entry point and console summary | builds all six Beijing variants from the specified inputs and presents per-variant observed/dense counts and validation observed share.
  - `tests/data_e/test_beijing_build.py` | `TestBeijingBuild` cases | covers nested station sets, directed/calm wind graphs, observed/dense masks and counts, and burst invariance of targets and Y masks.
  - `CHANGE_REPORT_E.md` | this entry | records this amendment.
- Shared Karachi files touched? none
- Default (no-flag) behavior of Karachi A-F changed? no
- Already present, not changed: `src/data_e/knowair_graphs.py`, the Beijing input parquet/CSV/scaler/handoff files, and all Karachi A-F files.
- Assumptions made or things not done: Observed PM2.5 scaler values are selected where `pm25_observed_mask == 1` and `pm25_raw` is finite; dense `pm25_wang_interp` statistics are recorded as a diagnostic only, not asserted against the scaler source.
- Possible risks or things I could not verify: No scripts or tests were run as instructed. The exact source schema, scaler comparisons, generated output values, and test execution remain unverified.

## Step "Beijing builder" - 2026-12-01 17:50 +05:00
- Files changed: `CHANGE_REPORT_E.md` only
- Per file:
  - `scripts/data_e/build_beijing.py` | already present; not modified | the requested path exists, and the instruction prohibited editing existing files.
  - `src/data_e/beijing_build.py` | already present; not modified | the requested path exists, and the instruction prohibited editing existing files.
  - `tests/data_e/test_beijing_build.py` | already present; not modified | the requested path exists, and the instruction prohibited editing existing files.
  - `CHANGE_REPORT_E.md` | appended this entry | records the existing files and the changes that could not be made under the new-files-only restriction.
- Files written per split and top-level: none; the builder was not run. Its existing implementation is configured to write the train/validation/test arrays and top-level files listed in the preceding Beijing builder entry.
- Shared Karachi files touched? none in this step.
- Default (no-flag) behavior of Karachi A-F changed? no; no code files were changed.
- Already present, not changed: the three requested Beijing builder files and `src/data_e/knowair_graphs.py`.
- Assumptions made or things not done: The current builder/helper/test files were treated as existing and therefore out of scope for editing. On inspection, `beijing_build.py` metadata does not include the newly specified `loss_scope: "targets_only"` field, and the existing test does not explicitly assert the full-array relation `imputed_flag = 1 - M_mask`; these requested details were not added because doing so requires editing existing files.
- Possible risks or things I could not verify: No scripts or tests were run. No Beijing output folders were generated in this step, and runtime behavior against the input dataset remains unverified.

## Step "Beijing builder split-check fix" - 2026-12-02 00:18 +05:00
- Files changed: `src/data_e/beijing_build.py`, `tests/data_e/test_beijing_build.py`, `CHANGE_REPORT_E.md`
- Root cause: `SPLITS` is `("train", "validation", "test")`, matching the input category values after string conversion. Before the fix, `labels` at lines 178-182 contained full split names, but `expected_labels` used `np.full(..., dtype=str)` at line 186. Bare NumPy `str` selects a one-character Unicode width there, so `"validation"` became `"v"` (and the other names their first character); `np.array_equal(labels, expected_labels)` consequently returned false even though the time-ordered blocks were correct.
- Per file:
  - `src/data_e/beijing_build.py` | `pivot_beijing_frame` and `build_variant_arrays` | converts split values to Python strings and validates their run-length sequence against the ordered `SPLITS` tuple, avoiding fixed-width NumPy label arrays while still rejecting missing, reordered, or interleaved blocks; keeps the hourly-grid check.
  - `tests/data_e/test_beijing_build.py` | synthetic split-frame helper and pivot tests | covers correct order, swapped validation/test rejection, and category-typed split acceptance.
  - `CHANGE_REPORT_E.md` | this entry | records the cause and changes.
- Other fragile places found and fixed: Categorical split values are normalized to strings before group/reindex; split labels remain object strings for downstream split selection. No other change was needed: timestamp parsing already uses `utc=True`, `node_idx` is converted to `int64`, split reindexing occurs after string normalization, and dense PM2.5 NaNs are preserved/handled with finite masks and guarded `nanmax`/`nanmin`.
- Shared Karachi files touched? none
- Default (no-flag) behavior of Karachi A-F changed? no
- Possible risks or things I could not verify: Tests and the builder were not run as instructed. The exact behavior of the supplied parquet was not re-executed; the report's failure explanation is based on the prior `np.full(..., dtype=str)` implementation and the supplied verified split facts.

## Step "Dataset E report exporter" - 2026-12-02
- Files changed: `scripts/data_e/export_report_data_e.py` (new), `CHANGE_REPORT_E.md` (appended)
- Per file:
  - `scripts/data_e/export_report_data_e.py` | run discovery, metadata loading, validation scoring, CSV generation, and README generation | collates the requested Dataset E reports without modifying source results or loading test-split arrays.
  - `scripts/data_e/export_report_data_e.py` | `_error_groups`, `_target_arrays`, `_prediction_sample` | handles group-mask dimensions and UTC timestamps, uses non-overlapping PM2.5 bins, and indexes observation masks per station.
  - `scripts/data_e/export_report_data_e.py` | `_discover_runs`, `_run_time_rows`, `_build_epochs`, `_build_graph_tables`, `_write_readme` | includes direct baseline folders, records incomplete/missing inputs and available predictions, and emits the requested run, station, graph, and history details.
  - `CHANGE_REPORT_E.md` | this entry | records the exporter and its limits.
- Shared Karachi files touched? none.
- Default behavior of Karachi A-F changed? no.
- Already present, not changed: Dataset E runner and dataset/metric helpers; result folders, built metadata and train/validation artifacts, and KnowAir station metadata were read-only inputs.
- Assumptions or not done: The exporter follows the requested `results_data_e/<dataset>/<model>` layouts and writes CSV/TXT only under `results_data_e/report_data/`. Test arrays were not opened, so test date ranges and raw PM2.5 statistics are intentionally blank. Peak GPU memory and parameter count remain blank if no source log records them.
- Risks or unverified: The exporter and tests were not run, as instructed; generated table contents, runtime compatibility, and total output size remain unverified.

## Step "Beijing dataset and runner" - 2026-12-02 09:10 +05:00
- Files changed: `src/data_e/dataset_beijing.py` (new), `scripts/data_e/run_beijing.py` (new), `CHANGE_REPORT_E.md` (appended)
- Per file:
  - `src/data_e/dataset_beijing.py` | `WindowedBeijingDataset.__init__`, `_validate_arrays`, `__getitem__`, and target accessors | memory-maps split-local arrays, validates metadata/window bounds, locks `test` unless `allow_test=True`, returns the five-tensor training tuple, and exposes raw/z-space targets and observed/dense masks.
  - `src/data_e/dataset_beijing.py` | mask handling in `__getitem__` | checks `X_features[...,6] == 1 - M_mask`, and masks training loss to observed target stations using `Y_mask AND eval_node_mask`; this makes N34/N05 comparisons differ by neighbor inputs, not training-label scope.
  - `scripts/data_e/run_beijing.py` | CLI, loaders, graph/model setup, `_FitProgress`, and `_run` | adds the Beijing-specific train/validation path, requested graph modes and burst-only offline-source mask option, training progress, checkpointing, validation prediction, metrics, and outputs without changing Dataset E or shared/Karachi code.
  - `scripts/data_e/run_beijing.py` | validation inversion and metric path | saves raw-unit predictions before scoring; writes `metrics.json` for `Y_mask_dense` when available and `metrics_observed.json` for `Y_mask`, both restricted by `eval_node_mask`, with recomputed and metadata count checks.
  - `CHANGE_REPORT_E.md` | this entry | records inspected builder/interface facts and the implementation.
- Read findings and mismatches: Beijing split folders are `train`, `validation`, and `test`; arrays are continuous, with `X_features (T,N,7)` ordered `[pm25_dense_z,temp_z,press_z,rh_z,u_wind_z,v_wind_z,imputed_flag]`, `F_meteo (T,N,5)`, target/mask arrays `(T,N)`, and `Wind_Graphs (T,N,N)` stored as per-timestep `uint8`; windows are represented only by `sample_start_indices`. `M_mask=1` means input available and channel 6 is `1-M_mask`. N34 `eval_node_mask.npy` is boolean with shape `(34,)`; builder metadata identifies five target stations. `build_report.json` records variant/burst status, original and target stations, per-split checks, missing shares, mean graph edges, wind-source note, and scaler cross-checks. The actual metadata has `T_in=T_out=24`, `step_hours=1`, 7 input channels, and 5 meteo channels. It reports `expected_val_cells=158366` for observed `Y_mask` and `expected_val_cells_dense=164304` for dense `Y_mask_dense`; these are distinct counts, so the dense primary metric must use the latter and the observed metric the former. Existing `run_e.py`/`dataset_e.py` are KnowAir-specific (8-step windows, 18/17 channels, validation alias `val`, and an observed-mask metric path); they are not reused or modified.
- Shared Karachi files touched? none.
- Default behavior of Karachi A-F changed? no.
- Already present, not changed: `src/data_e/beijing_build.py`, Beijing built arrays/metadata/reports, `scripts/data_e/run_e.py`, `src/data_e/dataset_e.py`, `src/engine/training.py`, `src/engine/metrics_extra.py`, and `src/models/wind_gated_stgnn.py`.
- Assumptions or not done: The runner treats `Y_target_z.npy` as the dense standardized target and `PM25_raw.npy` as the corresponding raw-unit dense target; the observed and dense masks select their respective metric populations. Smoke runs use two epochs and at most four batches per fit epoch, with full validation prediction afterward. The runner never opens the test split.
- Risks or unverified: No scripts or tests were run as instructed. End-to-end training, the inverse/count checks against the generated arrays, plotting, and the final output contents remain unverified.

## Step "Beijing runner scaler transform lookup" - 2026-12-02 10:08 +05:00
- Files changed: `scripts/data_e/run_beijing.py`, `CHANGE_REPORT_E.md`
- Per file:
  - `scripts/data_e/run_beijing.py` | `_run` target-transform configuration | reads the authoritative `target_transform` from `scaler_stats.json`; treats the metadata field as optional and validates agreement when present, avoiding the observed `KeyError`.
  - `CHANGE_REPORT_E.md` | this entry | records the runtime-reported mismatch and correction.
- Root cause: `src/data_e/beijing_build.py` writes `"target_transform": "zscore"` in `scaler_stats.json` but does not put that key in `metadata.json`; the runner incorrectly indexed `metadata["target_transform"]`.
- Shared Karachi files touched? none.
- Default behavior of Karachi A-F changed? no.
- Already present, not changed: Beijing builder metadata/scaler files and all shared training, metric, and model modules.
- Assumptions or not done: `scaler_stats.json` remains the source of truth for the transform; metadata is cross-checked only if it includes the optional key.
- Risks or unverified: The smoke command was not rerun and no other code was executed, as instructed; subsequent runtime behavior remains unverified.
