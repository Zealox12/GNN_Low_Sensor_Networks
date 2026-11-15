# Phase 2 main runs

Weather mode: oracle future weather (ERA5 actuals).
Development runs use training and validation splits only. The test split remains locked.

B and C are tied within seed noise: seed-averaged validation MAE is 5.3450 µg/m³ for C and 5.3745 µg/m³ for B, a numerical gap of 0.0295 against C's seed SD of 0.1267. C was chosen by the pre-run rule: lowest seed-averaged validation MAE. A was clearly worse (5.9184 µg/m³).

Per-run metrics are in `summary.csv`; per-seed means and standard deviations for overall, station, horizon, and month scopes are in `validation_seed_metrics.csv`.

| Variant | Seed | Ablation | Weather mode | Validation MAE | Validation RMSE | Best epoch | Train seconds | Peak GPU GB |
|---|---:|---|---|---:|---:|---:|---:|---:|
| A | 42 | none | oracle future weather (ERA5 actuals) | 5.9947 | 9.0912 | 17 | 1028.8 | 0.060 |
| A | 43 | none | oracle future weather (ERA5 actuals) | 5.8362 | 8.9590 | 12 | 503.6 | 0.060 |
| A | 44 | none | oracle future weather (ERA5 actuals) | 5.9242 | 8.9972 | 18 | 739.5 | 0.060 |
| B | 42 | none | oracle future weather (ERA5 actuals) | 5.4092 | 8.7194 | 9 | 244.6 | 0.060 |
| B | 43 | none | oracle future weather (ERA5 actuals) | 5.2437 | 8.3931 | 11 | 270.7 | 0.060 |
| B | 44 | none | oracle future weather (ERA5 actuals) | 5.4707 | 8.9571 | 8 | 229.5 | 0.060 |
| C | 42 | none | oracle future weather (ERA5 actuals) | 5.3398 | 8.6897 | 14 | 297.4 | 0.060 |
| C | 43 | none | oracle future weather (ERA5 actuals) | 5.2210 | 8.3647 | 11 | 264.4 | 0.060 |
| C | 44 | none | oracle future weather (ERA5 actuals) | 5.4742 | 8.9621 | 8 | 217.7 | 0.060 |
| C | 42 | mse_loss | oracle future weather (ERA5 actuals) | 5.4424 | 8.7460 | 12 | 750.1 | 0.060 |
| C | 42 | no_future_weather | oracle future weather (ERA5 actuals) | 5.3081 | 8.6926 | 9 | 239.2 | 0.060 |
| C | 42 | no_graph | oracle future weather (ERA5 actuals) | 5.0360 | 8.1490 | 4 | 262.0 | 0.055 |
| C | 42 | no_temporal_attention | oracle future weather (ERA5 actuals) | 5.4297 | 8.8085 | 5 | 343.0 | 0.060 |
| C | 43 | mse_loss | oracle future weather (ERA5 actuals) | 5.2073 | 8.4573 | 11 | 827.5 | 0.060 |
| C | 43 | no_future_weather | oracle future weather (ERA5 actuals) | 5.2670 | 8.5661 | 11 | 269.8 | 0.060 |
| C | 43 | no_graph | oracle future weather (ERA5 actuals) | 5.0497 | 8.1597 | 9 | 293.3 | 0.055 |
| C | 43 | no_temporal_attention | oracle future weather (ERA5 actuals) | 5.3096 | 8.6175 | 7 | 158.8 | 0.060 |
| C | 44 | mse_loss | oracle future weather (ERA5 actuals) | 5.5055 | 8.9712 | 5 | 641.4 | 0.060 |
| C | 44 | no_future_weather | oracle future weather (ERA5 actuals) | 5.4669 | 8.7654 | 10 | 352.4 | 0.060 |
| C | 44 | no_graph | oracle future weather (ERA5 actuals) | 5.0886 | 8.2260 | 2 | 213.7 | 0.055 |
| C | 44 | no_temporal_attention | oracle future weather (ERA5 actuals) | 5.4719 | 8.9207 | 5 | 140.4 | 0.060 |

## Same-hour-yesterday comparisons

### Variant A / none
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 3/24 (steps: 1, 2, 3); RMSE horizon wins 21/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 19/24 (steps: 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21); RMSE horizon wins 23/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant A / none
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 3/24 (steps: 1, 2, 3); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 19/24 (steps: 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant A / none
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 4/24 (steps: 1, 2, 3, 4); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 19/24 (steps: 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21); RMSE horizon wins 23/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant B / none
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 5/24 (steps: 1, 2, 3, 4, 5); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant B / none
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 7/24 (steps: 1, 2, 3, 4, 5, 6, 7); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant B / none
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 5/24 (steps: 1, 2, 3, 4, 5); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 20/24 (steps: 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 23/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / none
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 7/24 (steps: 1, 2, 3, 4, 5, 6, 7); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 22/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / none
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall beats baseline by both MAE and RMSE; MAE horizon wins 7/24 (steps: 1, 2, 3, 4, 5, 6, 7); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / none
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 5/24 (steps: 1, 2, 3, 4, 5); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 20/24 (steps: 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 23/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / mse_loss
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 5/24 (steps: 1, 2, 3, 4, 5); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / no_future_weather
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 6/24 (steps: 1, 2, 3, 4, 5, 6); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / no_graph
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall beats baseline by both MAE and RMSE; MAE horizon wins 12/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / no_temporal_attention
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 5/24 (steps: 1, 2, 3, 4, 5); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 23/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / mse_loss
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall beats baseline by both MAE and RMSE; MAE horizon wins 7/24 (steps: 1, 2, 3, 4, 5, 6, 7); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / no_future_weather
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 7/24 (steps: 1, 2, 3, 4, 5, 6, 7); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / no_graph
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall beats baseline by both MAE and RMSE; MAE horizon wins 12/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / no_temporal_attention
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 7/24 (steps: 1, 2, 3, 4, 5, 6, 7); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 23/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / mse_loss
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 5/24 (steps: 1, 2, 3, 4, 5); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 23/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / no_future_weather
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 5/24 (steps: 1, 2, 3, 4, 5); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / no_graph
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall beats baseline by both MAE and RMSE; MAE horizon wins 11/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

### Variant C / no_temporal_attention
- validation, `yesterday_observed` vs `same_hour_yesterday`: overall does not beat baseline by both MAE and RMSE; MAE horizon wins 5/24 (steps: 1, 2, 3, 4, 5); RMSE horizon wins 24/24 (steps: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).
- validation, `persistence_available` vs `last_observed_persistence`: overall beats baseline by both MAE and RMSE; MAE horizon wins 21/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22); RMSE horizon wins 23/24 (steps: 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24).

## Caveats

- These main runs use oracle future weather (ERA5 actuals), an optimistic information setting.
- A and B use log-space target transforms; C additionally clips training targets while validation targets remain unclipped. These choices can affect raw-unit forecast errors; baselines use raw observations.
- The network covers only five stations.
- Means and standard deviations summarize the completed seeds only; incomplete variant/seed sets are not ranked.

## Additional validation metrics and figures

The additional masked-valid metrics (MAE, RMSE, R², nMAE, paired baseline skill, temporal/station/horizon/month scopes, and spatial R²) are in `extra_metrics.csv`; target-calendar-day bootstrap intervals are in `extra_metrics_bootstrap.csv`. Definitions and summary tables are in `extra_metrics.md`. Pooled spatial R² uses each `(target timestamp, horizon step)` independently, with minimum three- and four-station reports; predictions are never averaged across horizons. Per-horizon spatial medians are descriptive, while pooled spatial quantiles have 95% day-block bootstrap intervals.

Seed-averaged main-run validation MAE/RMSE/R²:

| Variant | MAE mean ± SD (µg/m³) | RMSE mean ± SD (µg/m³) | R² mean ± SD |
|---|---:|---:|---:|
| A | 5.9184 ± 0.0794 | 9.0158 ± 0.0680 | 0.4252 ± 0.0087 |
| B | 5.3745 ± 0.1174 | 8.6899 ± 0.2832 | 0.4656 ± 0.0347 |
| C | 5.3450 ± 0.1267 | 8.6722 ± 0.2991 | 0.4678 ± 0.0366 |

B and C remain tied within seed noise. The B/C weather-LSTM validation MAEs were 5.1217 ± 0.0452 and 5.0861 ± 0.0821 µg/m³, respectively; these validation results do not change the approved variant or unlock the test split. Some station-level R² and spatial lower quartiles are negative and are reported without clipping.

Corrected validation-only figures and their regeneration commands are listed in `figures/README.md`. The train-versus-validation check evaluated the nine main best checkpoints in CUDA eval mode and used raw masked-valid train targets; no checkpoint was changed. Metric cross-checking against saved validation metrics compared 8,019 MAE/RMSE/R² values with a maximum absolute difference of 3.64e-8. No test arrays, predictions, or metrics were read.
