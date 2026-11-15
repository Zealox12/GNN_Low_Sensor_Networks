# Validation-only Phase 2 figures

The figures use masked-valid validation targets only. No test arrays or metrics are accessed.

| File | What it shows | Split | Variants / mode | Seeds |
|---|---|---|---|---|
| `validation_overall_metrics_seed_summary.png` | MAE, RMSE and R² for A/B/C and both baselines; bars show seed mean ± sample SD | Validation | A, B, C; oracle future weather (ERA5 actuals) | 42–44 |
| `validation_ablation_weather_mae_corrected.png` | Validation MAE for main runs, C ablations, and B/C weather-LSTM runs | Validation | A/B/C, C ablations, B/C predicted future weather (weather LSTM) | 42–44 |
| `validation_horizon_curves_seed_summary.png` | MAE and R² by horizon for A/B/C and both baselines | Validation | A, B, C; oracle future weather (ERA5 actuals) | 42–44 |
| `validation_timeseries_all_variants_horizon1_corrected.png` | Horizon-1 actuals, A/B/C forecasts, and same-hour-yesterday baseline by station; missing targets remain gaps | Validation | A/B/C; oracle future weather (ERA5 actuals) | 42 |
| `validation_loss_curves_corrected.png` | Train and validation masked loss with best epoch for A/B/C | Train and validation | A/B/C; oracle future weather (ERA5 actuals) | 42 |
| `train_validation_generalization_corrected.png` | Best-checkpoint MAE on raw masked-valid train and validation targets | Train and validation | A/B/C; oracle future weather (ERA5 actuals) | 42–44 |

`train_validation_metrics.csv` contains the numeric values for the generalization figure. The long metric and bootstrap tables are in `../extra_metrics.csv` and `../extra_metrics_bootstrap.csv`.

To regenerate the reports and figures:

```powershell
.\.venv\Scripts\python.exe scripts\report_phase2_extra_metrics.py --bootstrap-resamples 2000
.\.venv\Scripts\python.exe scripts\make_validation_phase2_figures.py
```

The following earlier draft figures are preserved and superseded by the files listed above: `validation_overall_metrics.png` has missing model bars; `validation_overall_metrics_corrected.png` has valid values but an inaccurate seed caption; `validation_ablation_weather_mae.png`, `validation_loss_curves.png`, and `train_validation_generalization.png` have older captions; `validation_horizon_curves.png` has valid values but an inaccurate seed caption; `validation_timeseries_horizon1.png` and `validation_timeseries_all_variants_horizon1.png` connect across missing targets. Use the explicitly listed replacement figures instead.
