# Validation-only extra metrics

Weather modes are reported as **oracle future weather (ERA5 actuals)** or **predicted future weather (weather LSTM)**. No test split was read.

## Definitions

- MAE = mean(|y - prediction|), RMSE = sqrt(mean((y - prediction)^2)).
- R² = 1 - SSE / sum((y - mean(y))²), using masked-valid targets and the mean in the same split and scope; it may be negative.
- nMAE = MAE / mean(masked-valid target) for the same split and scope.
- MAE and RMSE skill = 1 - model error / baseline error, evaluated on the identical paired-valid rows.
- Temporal R² uses each station's full set of masked-valid forecast rows pooled across horizons; horizon and station R² are separately scoped in the CSV.
- Spatial R² is computed per (target timestamp, horizon step), never averaging across horizons. Only masked-valid stations are considered; zero-variance actual values are excluded. Both minimum 3 and minimum 4 station thresholds are reported, including per-horizon medians and exclusion fractions.
- Bootstrap intervals use 2,000 (or the requested number of) target-calendar-day block resamples for overall, station, horizon, horizon-group, and month scopes; all forecasts belonging to a sampled day are kept together. Intervals are percentile 95% CIs. Pooled spatial R² quantiles also receive day-block bootstrap intervals; per-horizon spatial medians are reported descriptively.
- Seed means and sample standard deviations are calculated across available seeds 42, 43 and 44; incomplete seed groups remain visible at the individual-seed level.

## Seed-averaged validation overall metrics

| Variant | Weather mode | MAE mean ± SD | RMSE mean ± SD | R² mean ± SD | nMAE mean ± SD |
|---|---|---:|---:|---:|---:|
| A | oracle future weather (ERA5 actuals) | 5.9184 ± 0.0794 | 9.0158 ± 0.0680 | 0.4252 ± 0.0087 | 0.2773 ± 0.0037 |
| B | oracle future weather (ERA5 actuals) | 5.3745 ± 0.1174 | 8.6899 ± 0.2832 | 0.4656 ± 0.0347 | 0.2518 ± 0.0055 |
| B | predicted future weather (weather LSTM) | 5.1217 ± 0.0452 | 8.3270 ± 0.1059 | 0.5096 ± 0.0124 | 0.2399 ± 0.0021 |
| C | oracle future weather (ERA5 actuals) | 5.3450 ± 0.1267 | 8.6722 ± 0.2991 | 0.4678 ± 0.0366 | 0.2504 ± 0.0059 |
| C | predicted future weather (weather LSTM) | 5.0861 ± 0.0821 | 8.2927 ± 0.1669 | 0.5136 ± 0.0197 | 0.2383 ± 0.0038 |

## Overall baseline and paired-skill results

| Variant | Weather mode | Baseline | MAE mean | RMSE mean | R² mean | Model MAE skill | Model RMSE skill |
|---|---|---|---:|---:|---:|---:|---:|
| A | oracle future weather (ERA5 actuals) | same-hour-yesterday (observed subset) | 5.2420 | 9.6626 | 0.3441 | — | — |
| A | oracle future weather (ERA5 actuals) | last-observed persistence | 6.3177 | 10.8168 | 0.1726 | — | — |
| A | oracle future weather (ERA5 actuals) | skill vs same-hour-yesterday | — | — | — | -0.1284 | 0.0645 |
| A | oracle future weather (ERA5 actuals) | skill vs persistence | — | — | — | 0.0632 | 0.1665 |
| B | oracle future weather (ERA5 actuals) | same-hour-yesterday (observed subset) | 5.2420 | 9.6626 | 0.3441 | — | — |
| B | oracle future weather (ERA5 actuals) | last-observed persistence | 6.3177 | 10.8168 | 0.1726 | — | — |
| B | oracle future weather (ERA5 actuals) | skill vs same-hour-yesterday | — | — | — | -0.0242 | 0.0980 |
| B | oracle future weather (ERA5 actuals) | skill vs persistence | — | — | — | 0.1493 | 0.1966 |
| B | predicted future weather (weather LSTM) | same-hour-yesterday (observed subset) | 5.2420 | 9.6626 | 0.3441 | — | — |
| B | predicted future weather (weather LSTM) | last-observed persistence | 6.3177 | 10.8168 | 0.1726 | — | — |
| B | predicted future weather (weather LSTM) | skill vs same-hour-yesterday | — | — | — | 0.0240 | 0.1357 |
| B | predicted future weather (weather LSTM) | skill vs persistence | — | — | — | 0.1893 | 0.2302 |
| C | oracle future weather (ERA5 actuals) | same-hour-yesterday (observed subset) | 5.2420 | 9.6626 | 0.3441 | — | — |
| C | oracle future weather (ERA5 actuals) | last-observed persistence | 6.3177 | 10.8168 | 0.1726 | — | — |
| C | oracle future weather (ERA5 actuals) | skill vs same-hour-yesterday | — | — | — | -0.0183 | 0.1000 |
| C | oracle future weather (ERA5 actuals) | skill vs persistence | — | — | — | 0.1540 | 0.1983 |
| C | predicted future weather (weather LSTM) | same-hour-yesterday (observed subset) | 5.2420 | 9.6626 | 0.3441 | — | — |
| C | predicted future weather (weather LSTM) | last-observed persistence | 6.3177 | 10.8168 | 0.1726 | — | — |
| C | predicted future weather (weather LSTM) | skill vs same-hour-yesterday | — | — | — | 0.0308 | 0.1393 |
| C | predicted future weather (weather LSTM) | skill vs persistence | — | — | — | 0.1949 | 0.2333 |

## Spatial R²

Values below are means across seed-level spatial medians; the CSV retains seed-level median, 25th/75th percentiles, valid pair counts, and exclusion fractions.

| Variant | Minimum valid stations | Pair R² median mean | Pair q25 mean | Pair q75 mean | Excluded fraction mean |
|---|---:|---:|---:|---:|---:|
| A | 3 | 0.4010 | -0.0485 | 0.6583 | 0.0007 |
| A | 4 | 0.4010 | -0.0485 | 0.6583 | 0.0022 |
| B | 3 | 0.4693 | 0.0941 | 0.7027 | 0.0007 |
| B | 4 | 0.4698 | 0.0948 | 0.7029 | 0.0022 |
| C | 3 | 0.4764 | 0.0995 | 0.7103 | 0.0007 |
| C | 4 | 0.4768 | 0.1006 | 0.7106 | 0.0022 |

The full long-format table contains overall, per-station, per-horizon, horizon-group and per-month metrics for models and both baselines, plus paired skill scores and spatial R² summaries.

## Bootstrap interval coverage

Bootstrap intervals were generated for 23976 scope/metric/skill records. See `extra_metrics_bootstrap.csv` for the 95% intervals.

## Scope and blindness

Only `validation_predictions.csv` and the verified pre-test raw extract were used. No test arrays, test predictions, test metrics, or final-test runner were accessed.
