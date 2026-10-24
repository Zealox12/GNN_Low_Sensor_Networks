# Phase 2 figures

Weather mode: **oracle future weather (ERA5 actuals)**, seed 42. Each PNG is 200 dpi on a white background and has a same-stem CSV containing the plotted values.

Command to regenerate all figures and per-figure CSVs:

```powershell
.\.venv\Scripts\python.exe scripts\make_phase2_figures.py
```

Figures:
- `fig01_overall_mae.png` — Overall MAE, grouped validation/test; same-hour-yesterday observed-only. Split: validation and test; variant: A/B/C and baselines; seed: 42. Data: `fig01_overall_mae.csv`.
- `fig02_overall_rmse.png` — Overall RMSE, grouped validation/test; same-hour-yesterday observed-only. Split: validation and test; variant: A/B/C and baselines; seed: 42. Data: `fig02_overall_rmse.csv`.
- `fig03_overall_r2.png` — Overall R^2, grouped validation/test; same-hour-yesterday observed-only. Split: validation and test; variant: A/B/C and baselines; seed: 42. Data: `fig03_overall_r2.csv`.
- `fig04_yesterday_observed_subset.png` — MAE, RMSE and R^2 on identical yesterday-observed targets. Split: validation and test; variant: A/B/C and same-hour-yesterday; seed: 42. Data: `fig04_yesterday_observed_subset.csv`.
- `fig05_per_station_mae.png` — Per-station MAE on the yesterday-observed matched subset. Split: validation and test; variant: A/B/C and same-hour-yesterday; seed: 42. Data: `fig05_per_station_mae.csv`.
- `fig06_per_station_r2.png` — Per-station R^2, including negative values, on the matched subset. Split: validation and test; variant: A/B/C and same-hour-yesterday; seed: 42. Data: `fig06_per_station_r2.csv`.
- `fig07_per_horizon_mae.png` — Per-horizon MAE on the yesterday-observed matched subset. Split: validation and test; variant: A/B/C, same-hour-yesterday, persistence; seed: 42. Data: `fig07_per_horizon_mae.csv`.
- `fig08_per_horizon_rmse.png` — Per-horizon RMSE on the yesterday-observed matched subset. Split: validation and test; variant: A/B/C, same-hour-yesterday, persistence; seed: 42. Data: `fig08_per_horizon_rmse.csv`.
- `fig09_per_horizon_r2.png` — Per-horizon R^2 on the yesterday-observed matched subset. Split: validation and test; variant: A/B/C, same-hour-yesterday, persistence; seed: 42. Data: `fig09_per_horizon_r2.csv`.
- `fig10_horizon_group_summary.png` — Horizon-group MAE and R^2, Model C vs same-hour-yesterday. Split: validation and test; variant: C and same-hour-yesterday; seed: 42. Data: `fig10_horizon_group_summary.csv`.
- `fig11_timeseries_validation.png` — Horizon-1 five-station time series; masked targets have gaps. Split: validation; variant: A/B/C and same-hour-yesterday; seed: 42. Data: `fig11_timeseries_validation.csv`.
- `fig12_timeseries_test.png` — Horizon-1 five-station time series; masked targets have gaps. Split: test; variant: A/B/C and same-hour-yesterday; seed: 42. Data: `fig12_timeseries_test.csv`.
- `fig13_zoom_validation.png` — Seven-day peak window, horizons 1 and 24, by station. Split: validation; variant: C and same-hour-yesterday; seed: 42. Data: `fig13_zoom_validation.csv`.
- `fig14_zoom_test.png` — Seven-day peak window, horizons 1 and 24, by station. Split: test; variant: C and same-hour-yesterday; seed: 42. Data: `fig14_zoom_test.csv`.
- `fig15_rolling_mae.png` — Rolling 24-hour masked-valid horizon-1 MAE with split boundary. Split: validation and test; variant: C and same-hour-yesterday; seed: 42. Data: `fig15_rolling_mae.csv`.
- `fig16_scatter_pred_vs_actual.png` — Model C predicted vs actual at horizons 1 and 24; alpha points and R^2. Split: validation and test; variant: C; seed: 42. Data: `fig16_scatter_pred_vs_actual.csv`.
- `fig17_error_distribution.png` — Test signed-error histograms with median and absolute-error 95th percentile. Split: test; variant: A/B/C; seed: 42. Data: `fig17_error_distribution.csv`.
- `fig18_loss_curves_all.png` — Train/validation standardized masked loss and best-epoch markers. Split: train and validation; variant: A/B/C; seed: 42. Data: `fig18_loss_curves_all.csv`.
- `fig19_generalization_gap.png` — Masked-valid raw-unit MAE using best checkpoint in eval mode. Split: train, validation and test; variant: A/B/C; seed: 42. Data: `fig19_generalization_gap.csv`.
- `fig20_pm25_distribution.png` — Raw PM2.5 distribution by station and saved split target timestamps. Split: train, validation and test; variant: raw observations; seed: 42. Data: `fig20_pm25_distribution.csv`.
- `fig21_summary_dashboard.png` — A4-landscape summary of overall metrics, horizon MAE and one test series. Split: validation and test; variant: A/B/C and baselines; seed: 42. Data: `fig21_summary_dashboard.csv`.

Overall metric values are read from `metrics_mae_rmse_r2.csv`; the script stops if prediction-derived overall MAE, RMSE or R^2 differs from that file by more than 1e-6. Masked-invalid targets are not scored.
