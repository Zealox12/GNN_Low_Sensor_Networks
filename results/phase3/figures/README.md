# Phase 3 validation figures

All model and baseline scores use validation predictions only. The loss
figure also shows saved training and validation optimization curves. No locked
split or checkpoint inference was performed by the figure generator. Seeds
are 42, 43, and 44; model error bars show the mean and sample standard
deviation (`ddof=1`) across those three seeds unless noted.

The compared variants are A, B, C, D, and F. Dataset E has no supplied run
outputs in the requested source folders and is not included. The script uses
the valid (timestamp, station, horizon) keys from D seed 42 as the common
mask, verifies identical masks across D/F and across each variant's seeds,
and verifies targets agree within 1e-4 µg/m³ on common keys.

Input differences matter when interpreting comparisons: A/B/C use
forward-filled inputs; D/F use zero-fill plus a mask; F also includes extra
time features. A/B/C were rescored on the D/F mask (159,075 cells; frozen
A/B/C numbers on 161,835 cells are in `results/phase2`). All five variants
are scored on the same 159,075 validation cells.

Same-hour-yesterday is evaluated only on its `yesterday_observed` paired
subset (155,347 cells). Last-observed persistence is evaluated only on its
`persistence_available` paired subset (156,113 cells). The figure generator
validates those counts and the saved baseline metrics. Overall baseline scores
and horizon curves use each baseline's own paired subset; horizon-level counts
vary by forecast step. Time-series traces are masked independently for each
baseline. Model scores use all 159,075 common-mask cells.

| File | Contents | Source data |
|---|---|---|
| `validation_overall_metrics_a_b_c_d_f.png` | MAE, RMSE, and R²; model mean ± sample SD plus both baselines, with cell counts in the figure caption | A/B/C/D/F `validation_predictions.csv`, seeds 42–44; baseline columns from D/F validation CSVs |
| `validation_horizon_metrics_a_b_c_d_f.png` | MAE and R² by forecast horizon; model seed mean ± sample SD plus both subset-specific baseline curves | A/B/C/D/F `validation_predictions.csv`, seeds 42–44 |
| `validation_horizon1_timeseries_a_b_c_d_f.png` | Horizon-1 validation actuals, all five seed-42 models, and the two individually masked baseline traces at each station | A/B/C/D/F `validation_predictions.csv`, seed 42 |
| `validation_loss_curves_seed42_a_b_c_d_f.png` | Train/validation loss and best epoch for all five variants | A/B/C `results/phase2/<variant>/seed_42/loss_curves.csv` and `config.json`; D/F `results/phase3/<variant>/seed_42/loss_curves.csv` and `run_log.json` |
| `validation_spatial_temporal_nmae_a_b_c_d_f.png` | Spatial R² median (minimum three stations), temporal station-median R², and nMAE; mean ± sample SD | A/B/C `validation_predictions.csv` (checked against `extra_metrics.csv`); D/F validation CSVs (checked against `run_log.json`) |

## Skipped figure

The train-versus-validation generalization-gap plot was not generated. D/F
`run_log.json` contains training window counts but no train metrics, and their
run folders contain no saved train-metric table. No train-split inference was
performed to create one.

The metrics were recomputed from saved prediction CSVs using the repository's
`metrics_extra` definitions and checked against the saved Phase 2 extra-metric
rows or Phase 3 run logs. The original Phase 2 figure generator and
`results/phase2` contents were not modified.
