# Development decision log

The test split is locked. Entries below contain validation-only evidence; runs do not automatically select a variant.

## 2026-10-24T20:49:27+00:00 — run evidence: variant A, seed 42, none, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 12.968943 / 15.516778 µg/m³ (n=161835).
- Validation same-hour-yesterday observed-subset MAE/RMSE: 5.242036 / 9.662554 µg/m³ (n=158683).
- Best epoch by validation loss: 1 (loss=0.06135435).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-24T21:13:02+00:00 — run evidence: variant A, seed 42, none, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.994692 / 9.091173 µg/m³ (R²=0.415558, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.988246 / 9.111573, baseline 5.242036 / 9.662554 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.994692 / 9.091173, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 17 (loss=0.01934448).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-24T21:21:53+00:00 — run evidence: variant A, seed 43, none, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.836215 / 8.958962 µg/m³ (R²=0.432433, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.837661 / 8.987602, baseline 5.242036 / 9.662554 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.836215 / 8.958962, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 12 (loss=0.01866722).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-24T21:34:37+00:00 — run evidence: variant A, seed 44, none, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.924237 / 8.997238 µg/m³ (R²=0.427573, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.920047 / 9.020096, baseline 5.242036 / 9.662554 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.924237 / 8.997238, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 18 (loss=0.01896197).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-24T21:39:12+00:00 — run evidence: variant B, seed 42, none, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.409248 / 8.719414 µg/m³ (R²=0.462379, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.403242 / 8.744565, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.409248 / 8.719414, baseline 6.317718 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 9 (loss=0.08340706).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-24T21:43:59+00:00 — run evidence: variant B, seed 43, none, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.243688 / 8.393058 µg/m³ (R²=0.501871, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.242538 / 8.420460, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.243688 / 8.393058, baseline 6.317718 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 11 (loss=0.07782879).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-24T21:48:31+00:00 — run evidence: variant B, seed 44, none, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.470708 / 8.957142 µg/m³ (R²=0.432664, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.461451 / 8.981992, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.470708 / 8.957142, baseline 6.317718 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 8 (loss=0.08517295).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-24T21:53:55+00:00 — run evidence: variant C, seed 42, none, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.339840 / 8.689665 µg/m³ (R²=0.466041, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.329556 / 8.710470, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.339840 / 8.689665, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 14 (loss=0.08328589).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-24T21:58:38+00:00 — run evidence: variant C, seed 43, none, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.221048 / 8.364678 µg/m³ (R²=0.505234, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.219726 / 8.391904, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.221048 / 8.364678, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 11 (loss=0.07859041).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-24T22:03:01+00:00 — run evidence: variant C, seed 44, none, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.474208 / 8.962118 µg/m³ (R²=0.432033, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.465305 / 8.987295, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.474208 / 8.962118, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 8 (loss=0.08632725).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-24T22:04:53+00:00 — run evidence: variant A, seed 42, none, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 12.968943 / 15.516778 µg/m³ (R²=-0.702569, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=13.019680 / 15.571117, baseline 5.242036 / 9.662554 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=12.968943 / 15.516778, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 1 (loss=0.06135436).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25 — Validation variant approval

- B and C are tied within seed noise on validation: seed-averaged MAE is 5.3450 µg/m³ for C and 5.3745 µg/m³ for B. The 0.0295 µg/m³ numerical gap is smaller than C's seed standard deviation of 0.1267 µg/m³.
- A was clearly worse, with seed-averaged validation MAE of 5.9184 µg/m³.
- The user approved C under the rule fixed before the runs: choose the lowest seed-averaged validation MAE. This is a rule-based selection; the B/C difference is not practically separable from seed variation.
- Next validation-only work: C's four ablations and weather-LSTM runs for C and B, each with seeds 42, 43, and 44. Training and evaluation opened only train/validation arrays; the variant metadata JSON (loaded for target-transform fields) also contains test-imputation summaries, which were not used. No test arrays, predictions, or metrics were opened.
- Static graph check: the current model has no static-graph mode. A comparison would require defining a fixed adjacency from training-only data and supplying it at every history time step, then training the same seeds/settings against the existing dynamic adjacency inputs.
- Extra-metric conventions confirmed: nMAE uses the mean masked-valid target in the same split/scope; MAE and RMSE skill scores are `1 - model error / baseline error` against both baselines on paired-valid samples; bootstrap uses target-calendar-day blocks, 2,000 resamples, 95% percentile intervals, and recomputes all metrics on each resample. Temporal, spatial, horizon-wise, station-wise, and pooled R² follow the detailed user definitions.
- Blocker: the first C `no_graph` ablation (seed 42, CUDA, batch 32) stopped with CUDA out of memory during training after epoch 8 had been logged. No batch size or other setting was changed, and no subsequent ablation or weather-LSTM run was started. Partial `best.pt`/`last.pt` and `run.log` are preserved at `results/phase2/C/seed_42/ablations/no_graph/`; no completed metrics or peak-memory measurement are available for this interrupted run.

## 2026-10-25T19:18:39+00:00 — run evidence: variant C, seed 42, no_graph, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.035981 / 8.148955 µg/m³ (R²=0.530424, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.024894 / 8.164004, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.035981 / 8.148955, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 4 (loss=0.07318600).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T19:24:57+00:00 — run evidence: variant C, seed 43, no_graph, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.049732 / 8.159705 µg/m³ (R²=0.529185, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.047021 / 8.186382, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.049732 / 8.159705, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 9 (loss=0.07395335).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T19:28:52+00:00 — run evidence: variant C, seed 44, no_graph, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.088572 / 8.225976 µg/m³ (R²=0.521506, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.082418 / 8.251572, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.088572 / 8.225976, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 2 (loss=0.07440451).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T19:34:51+00:00 — run evidence: variant C, seed 42, no_temporal_attention, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.429716 / 8.808464 µg/m³ (R²=0.451341, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.427389 / 8.838230, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.429716 / 8.808464, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 5 (loss=0.08573878).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T19:37:46+00:00 — run evidence: variant C, seed 43, no_temporal_attention, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.309609 / 8.617506 µg/m³ (R²=0.474872, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.308200 / 8.647372, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.309609 / 8.617506, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 7 (loss=0.08138876).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T19:40:25+00:00 — run evidence: variant C, seed 44, no_temporal_attention, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.471943 / 8.920651 µg/m³ (R²=0.437277, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.469216 / 8.951124, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.471943 / 8.920651, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 5 (loss=0.08688784).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T19:44:50+00:00 — run evidence: variant C, seed 42, no_future_weather, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.308059 / 8.692595 µg/m³ (R²=0.465681, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.306070 / 8.721906, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.308059 / 8.692595, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 9 (loss=0.08214228).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T19:49:36+00:00 — run evidence: variant C, seed 43, no_future_weather, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.266959 / 8.566127 µg/m³ (R²=0.481115, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.263106 / 8.591787, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.266959 / 8.566127, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 11 (loss=0.08166644).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T19:55:49+00:00 — run evidence: variant C, seed 44, no_future_weather, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.466895 / 8.765410 µg/m³ (R²=0.456692, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.466949 / 8.793544, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.466895 / 8.765410, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 10 (loss=0.08620849).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T20:08:44+00:00 — run evidence: variant C, seed 42, mse_loss, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.442376 / 8.746023 µg/m³ (R²=0.459093, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.438479 / 8.772796, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.442376 / 8.746023, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 12 (loss=0.17328572).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T20:22:57+00:00 — run evidence: variant C, seed 43, mse_loss, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.207321 / 8.457326 µg/m³ (R²=0.494213, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.203078 / 8.482831, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.207321 / 8.457326, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 11 (loss=0.16154476).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T20:34:15+00:00 — run evidence: variant C, seed 44, mse_loss, oracle future weather (ERA5 actuals)

- Validation model MAE/RMSE: 5.505489 / 8.971160 µg/m³ (R²=0.430886, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.500251 / 8.998270, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.505489 / 8.971160, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 5 (loss=0.17859955).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T20:57:26+00:00 — run evidence: variant C, seed 42, none, predicted future weather (weather LSTM)

- Validation model MAE/RMSE: 5.031524 / 8.190762 µg/m³ (R²=0.525594, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.026438 / 8.214955, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.031524 / 8.190762, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 15 (loss=0.12968362).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T21:18:10+00:00 — run evidence: variant C, seed 43, none, predicted future weather (weather LSTM)

- Validation model MAE/RMSE: 5.046286 / 8.202154 µg/m³ (R²=0.524273, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.041662 / 8.225801, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.046286 / 8.202154, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 11 (loss=0.12630342).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T21:39:58+00:00 — run evidence: variant C, seed 44, none, predicted future weather (weather LSTM)

- Validation model MAE/RMSE: 5.180538 / 8.485332 µg/m³ (R²=0.490857, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.174418 / 8.509738, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.180538 / 8.485332, baseline 6.317717 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 11 (loss=0.12806126).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T22:03:35+00:00 — run evidence: variant B, seed 42, none, predicted future weather (weather LSTM)

- Validation model MAE/RMSE: 5.154076 / 8.360854 µg/m³ (R²=0.505686, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.146603 / 8.383511, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.154076 / 8.360854, baseline 6.317718 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 15 (loss=0.13281048).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T22:11:05+00:00 — run evidence: variant B, seed 43, none, predicted future weather (weather LSTM)

- Validation model MAE/RMSE: 5.070072 / 8.208386 µg/m³ (R²=0.523550, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.065933 / 8.232766, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.070072 / 8.208386, baseline 6.317718 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 11 (loss=0.12598092).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25T22:18:13+00:00 — run evidence: variant B, seed 44, none, predicted future weather (weather LSTM)

- Validation model MAE/RMSE: 5.140953 / 8.411883 µg/m³ (R²=0.499634, n=161835).
- Validation same-hour-yesterday paired subset: model MAE/RMSE=5.135611 / 8.436545, baseline 5.242036 / 9.662555 µg/m³ (n=158683).
- Validation last-observed persistence paired subset: model MAE/RMSE=5.140953 / 8.411883, baseline 6.317718 / 10.816757 µg/m³ (n=161835).
- Best epoch by validation loss: 11 (loss=0.12607365).
- Decision: evidence recorded; no model/variant is selected automatically.

## 2026-10-25 — Additional validation metrics and figures

- The user confirmed pooled spatial R² is calculated for each `(target timestamp, horizon step)` pair, without averaging forecasts across horizons. Pairs use masked-valid stations, minimum station counts of four and three are both reported, and zero-variance actuals are skipped. The report includes pooled pairwise median and quartiles, per-horizon medians, pair counts, and exclusion fractions.
- Additional metrics were computed from 27 complete validation prediction files and the verified pre-test raw extract. These include masked-valid MAE/RMSE/R²/nMAE, paired MAE/RMSE skill against both baselines, station/horizon/horizon-group/month scopes, temporal station scopes, spatial R², and 2,000 target-calendar-day bootstrap resamples.
- Validation metric checks against the saved run `metrics.csv` files compared 8,019 MAE/RMSE/R² values; the maximum absolute difference was `3.64e-8`. No test split or test outputs were read.
- The train-versus-validation check loaded the nine main best checkpoints in CUDA evaluation mode and compared inverse-transformed predictions against raw masked-valid train targets. C's training labels are clipped, so the raw train labels were used for evaluation rather than the clipped standardized label tensor.
- Seed-averaged validation MAE remained `5.3450 ± 0.1267` µg/m³ for C and `5.3745 ± 0.1174` µg/m³ for B; the variants remain tied within seed noise. The weather-LSTM means were `5.1217 ± 0.0452` for B and `5.0861 ± 0.0821` for C. These validation results do not unlock the test split or change the approved variant.
- Some station-level and spatial lower-quartile R² values are negative; they are retained without clipping. Spatial bootstrap intervals are available for pooled all-horizon quantiles; per-horizon spatial medians are descriptive.
- The first plot drafts were preserved rather than removed. The figures README identifies the corrected versions. No test evaluation was run, and no checkpoint or model was modified.
