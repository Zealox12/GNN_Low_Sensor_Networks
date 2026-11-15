# Phase 3 report 1 — what exists today

This report describes the checked-out code before the Dataset D/F changes. Line
numbers refer to the source files in that state. It is an implementation
inventory, not a claim that the listed behavior has been independently rerun.

## A/B/C data loading

`config.py` maps A, B, and C to their processed-data directories and defaults
`DATA_DIR` to A ([config.py](../config.py#L4-L12)). The Phase 2 runner selects
the requested mapped directory unless `--data-dir` is supplied, then resolves
the transform variant and verifies that it matches the request
([scripts/run_phase2.py](../scripts/run_phase2.py#L889-L899)).

`HandoffDataset` in [src/engine/handoff_dataset.py](../src/engine/handoff_dataset.py#L24-L79)
loads pre-windowed arrays from `<data_dir>/<split>/`:

| Disk array | Expected shape | Dtype |
|---|---:|---|
| `X_history.npy` | `(samples, 24, 5, 7)` | `float32` |
| `Wind_Graphs.npy` | `(samples, 24, 5, 5)` | `int8` |
| `Future_Meteo.npy` | `(samples, 24, 5, 2)` | `float32` |
| `Y_target.npy` | `(samples, 24, 5)` | `float32` |
| `Y_mask.npy` | `(samples, 24, 5)` | `float32` |

It returns a five-item tuple `(x, adjacency, future_meteo, y, mask)`, rather
than a named mapping. In the runner these correspond to `X_history`,
`Wind_Graphs`, `Future_Meteo`, `Y_target`, and `Y_mask`. The existing loader
does not load `Y_target_raw.npy`; evaluation separately reads that reference
from disk ([scripts/run_phase2.py](../scripts/run_phase2.py#L323-L384)).
Validation and train are allowed by the development split guard; test loading
raises unless the explicit `allow_test_split` opt-in is passed
([src/engine/handoff_dataset.py](../src/engine/handoff_dataset.py#L10-L41)).

## Model input dimensions

`WindGatedSTGNN` defaults to seven input features, rejects any
`in_features != 7`, and passes that value to the spatial GAT
([src/models/wind_gated_stgnn.py](../src/models/wind_gated_stgnn.py#L15-L55)).
Its forward pass requires `(B, 24, N, 7)` and a matching
`(B, 24, N, N)` adjacency; future meteo is `(B, 24, N, 2)`
([src/models/wind_gated_stgnn.py](../src/models/wind_gated_stgnn.py#L73-L97)).
The station count is not configured as a separate model constant in that
forward check: it is inferred as `num_nodes` from the input, while the
handoff loader hardcodes five stations. The dataset builder verifies the
station count from its arrays. The recurrent decoder initializes from the
last standardized PM2.5 history channel, `x_history[:, -1, :, 0]`
([src/models/wind_gated_stgnn.py](../src/models/wind_gated_stgnn.py#L110-L119)).
The Bi-LSTM input width is the spatial-GAT output width when graphs are used,
and otherwise is the model input width
([src/models/temporal_seq2seq.py](../src/models/temporal_seq2seq.py#L14-L38)).

## Variant definitions and graph preparation

`config.py` currently defines only A/B/C and sets model `F = 7`,
`N = 5`, and input/output horizons to 24
([config.py](../config.py#L4-L25)). `scripts/run_phase2.py` currently exposes
only `("A", "B", "C")` for `--variant`
([scripts/run_phase2.py](../scripts/run_phase2.py#L1159-L1167)).
`scripts/build_variants.py` also defines only A/B/C
([scripts/build_variants.py](../scripts/build_variants.py#L12-L20)); its
verification checks that the variants' target masks agree
([scripts/build_variants.py](../scripts/build_variants.py#L912-L923)).

The existing graph reconstruction helper computes a bearing for each ordered
station pair, converts meteorological wind direction-from to wind-toward by
adding 180 degrees, admits an edge when the angular difference is at most 45
degrees, and sets the diagonal to one
([scripts/build_variants.py](../scripts/build_variants.py#L143-L176)).
This is the graph rule present in the repository; this report does not claim
that a D/F graph-agreement test has been run.

## Training, losses, metrics, and console output

`fit` uses masked Huber loss by default, AdamW, gradient clipping, and
ReduceLROnPlateau; its scheduler factor is 0.5 and patience is
`max(1, patience // 3)`. It selects the checkpoint with the lowest validation
loss and stops after the configured stale-epoch patience
([src/engine/training.py](../src/engine/training.py#L85-L132),
[src/engine/training.py](../src/engine/training.py#L182-L213)).
The masked Huber loss sanitizes missing targets and averages only over
observed mask cells ([src/engine/losses.py](../src/engine/losses.py#L6-L24)).

The runner's validation `metrics.csv` includes overall, per-station,
per-horizon, and (when timestamps are supplied) per-month MAE, RMSE, R², and
cell count; invalid targets are excluded by the mask
([scripts/run_phase2.py](../scripts/run_phase2.py#L106-L181)). The separate
`scripts/report_phase2_extra_metrics.py` consumes saved validation prediction
CSVs, verifies that their split is validation, and uses
`src/engine/metrics_extra.py` for MAE, RMSE, R², nMAE, temporal station-R²
summaries, and spatial R² at minimum three- and four-station thresholds
([scripts/report_phase2_extra_metrics.py](../scripts/report_phase2_extra_metrics.py#L242-L283),
[scripts/report_phase2_extra_metrics.py](../scripts/report_phase2_extra_metrics.py#L300-L322),
[scripts/report_phase2_extra_metrics.py](../scripts/report_phase2_extra_metrics.py#L126-L174)).

The current per-split console line reports MAE, RMSE, and valid count, but not
R², spatial R², temporal R², or nMAE. It also prints run identity,
hyperparameters, best epoch/loss, and elapsed training time
([scripts/run_phase2.py](../scripts/run_phase2.py#L991-L999),
[scripts/run_phase2.py](../scripts/run_phase2.py#L1104-L1135)).

## Outputs written by an existing Phase 2 run

The runner writes ordinary A/B/C runs beneath
`results/phase2/<variant>/seed_<seed>/` (or
`results/phase2_weather/` in weather-LSTM mode). Smoke and ablation runs use
subdirectories beneath that root. It refuses to overwrite a run with an
existing `config.json` ([scripts/run_phase2.py](../scripts/run_phase2.py#L905-L921)).
The runner writes:

- `config.json`, `transform_stats.json`, `git_commit.txt`, and `run.log`
  ([scripts/run_phase2.py](../scripts/run_phase2.py#L953-L989)).
- `best.pt` and `last.pt` checkpoints from the training loop
  ([scripts/run_phase2.py](../scripts/run_phase2.py#L1019-L1053),
  [src/engine/training.py](../src/engine/training.py#L145-L181)).
- `loss_curves.csv` and `loss_curves.png`
  ([scripts/run_phase2.py](../scripts/run_phase2.py#L490-L505)).
- `validation_predictions.csv` and `metrics.csv` for the validation-only
  evaluation in this runner ([scripts/run_phase2.py](../scripts/run_phase2.py#L1074-L1110)).

`config.json` is written before and after the run; the latter includes best
epoch, best validation loss, training seconds, peak GPU memory, and completed
epochs ([scripts/run_phase2.py](../scripts/run_phase2.py#L953-L989),
[scripts/run_phase2.py](../scripts/run_phase2.py#L1111-L1125)). The current
runner's generated aggregate summary is under `results/phase2/`
([scripts/run_phase2.py](../scripts/run_phase2.py#L747-L765),
[scripts/run_phase2.py](../scripts/run_phase2.py#L886-L887)).

## Not verified

- No training or inference was run to produce this report.
- The exact A/B/C run output contents above are established from the runner
  code. The current checked-in repository does not establish that every
  documented example file exists for every seed.
- The output behavior of the extra-metrics reporting script beyond the
  validation-only inputs and metric paths cited above was not audited here.
- No D/F dataset loading, window-count calculation, graph reconstruction
  comparison, or D/F run behavior exists in this current-state report.
