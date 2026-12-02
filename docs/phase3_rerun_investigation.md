# Phase 3 D/F rerun investigation

## Scope and conclusion

This is the read-only investigation of the existing D/F runs. No training was
run, and no locked-split data was opened, plotted, or included. The Phase 3
training code has no post-run source changes in the current branch; the only
post-run source addition in `src/`, `scripts/`, `config.py`, or `tests/` is the
validation-figure generator at
[make_phase3_figures.py](../scripts/make_phase3_figures.py). It reads saved
validation predictions and writes plots; it does not change training or
evaluation behavior.

D/F run output is missing `loss_curves.csv`, `loss_curves.png`, and
`metrics.csv`. The runner receives per-epoch history from `fit()` but does not
serialize it. The proposed output-only patch and rerun commands are at the end
of this document.

## Git state and changes after the runs

The inspected branch was `phase3/datasets-def`, at `5d3180e`. The recent log
was:

```text
5d3180e Add Phase 3 validation figures
b6f1c40 docs: report Phase 3 D/F changes
cf7ff84 Fix isolated A regression evaluation
a58117a feat: add Phase 3 validation reporting tools
ea94e05 feat: route D and F through Phase 3 training
7d11ef0 feat: add continuous D and F window datasets
9f07a7a docs: record Phase 3 current-state audit
6200bbd Remove A/B/C outputs from Phase 3 branch (kept at tag phase2-abc-frozen)
7f320ed Add current changes
9cb4b70 Add Phase 2 weather-LSTM results and modeling audit
```

`git status --short` showed 68 tracked deletions in the pre-existing
data/docs/legacy-results areas and untracked result directories, including
`results/phase2`, `results/phase2_weather`, and `results/phase3`. These were
not modified by the investigation. The working-tree `git diff --stat` showed
those same 68 deletions and 43,723 deleted lines; it did not describe changes
made by this investigation.

The D/F seed-42 run logs record:

| Variant | Commit hash | Dirty worktree | Start UTC | End UTC |
|---|---|---:|---|---|
| D | `b6f1c40d1b318c4de7a9ac0755f0170750b6883f` | true | `2026-11-15T18:49:14+00:00` | `2026-11-15T18:59:30+00:00` |
| F | `b6f1c40d1b318c4de7a9ac0755f0170750b6883f` | true | `2026-11-15T19:18:46+00:00` | `2026-11-15T19:28:13+00:00` |

The D/F train and validation input files have modification times before those
runs. The code file added afterward is
[make_phase3_figures.py](../scripts/make_phase3_figures.py), modified at
`2026-11-15T20:10:13.584Z` and committed in `5d3180e`. Its 856 added lines
load/validate saved validation predictions, recompute metrics for comparison,
and generate figures/README. It does not call training or modify saved
predictions or metrics. An ignored bytecode cache for that script also has a
post-run timestamp; it is not tracked source code.

Because both run logs say `dirty_worktree: true`, their commit hash alone
cannot establish the exact uncommitted workspace state used during those
runs. No later committed changes to the D/F pipeline, model, training module,
configuration, or tests were found.

## Relevant code findings

The full D/F implementation is in
[phase3_pipeline.py](../src/engine/phase3_pipeline.py). Relevant locations:

- `_metric_report` uses the shared `metrics_extra` functions for overall,
  spatial, and temporal metrics, and calculates metrics for both baselines.
- `run_phase3` invokes `fit()` at lines 478–493 and receives `history`.
- It writes `validation_predictions.csv` at lines 554–566, updates
  `config.json` at lines 586–597, and writes `run_log.json` at lines 598–620.
- It records only `len(history)` in the config/run log; it does not write
  history rows to a curve CSV or plot.
- The runner does not write a `metrics.csv`.
- The existing overwrite guard at lines 385–386 refuses to proceed if either
  `run_log.json` or `config.json` already exists in the output directory. It
  does not test merely for an existing directory or checkpoint.

In [run_phase2.py](../scripts/run_phase2.py), `write_curves` at lines 499–514
writes `loss_curves.csv` from the returned history and plots `train_loss` and
`val_loss` to `loss_curves.png`. `metric_rows` at lines 144–263 builds the
Phase 2 metric rows, `write_csv` serializes them, and the runner calls
`write_csv(output_dir / "metrics.csv", all_metrics)` at line 1133.

In [training.py](../src/engine/training.py), `fit()` at lines 85–101 returns
`list[dict[str, Any]]`. Each row includes epoch, train/validation total loss,
learning rate, train/validation forecast loss, train/validation weather loss,
and weather mode. CUDA runs add current and maximum allocated GPU memory.
`fit()` returns the full history at line 216. Its seeding code sets Python,
NumPy, and Torch seeds and enables cuDNN deterministic mode.

The full current aggregator is
[aggregate_phase3.py](../scripts/aggregate_phase3.py). It reads only
`validation_predictions.csv`, computes MAE/RMSE/R²/spatial R²/temporal R²/nMAE
using `metrics_extra`, and writes:

```text
results/phase3/seed_aggregates.csv
results/phase3/seed_aggregates.md
```

The Phase 2 extra-metric generator is
[report_phase2_extra_metrics.py](../scripts/report_phase2_extra_metrics.py).
It calculates nMAE through `metric_values`, spatial R² at timestamp/horizon
pairs with minimum-station thresholds, and temporal R² as the median of
finite station R² values. It adds seed means/sample SD and writes
`results/phase2/extra_metrics.csv`,
`results/phase2/extra_metrics_bootstrap.csv`, and
`results/phase2/extra_metrics.md`. It searches both Phase 2 roots for eligible
runs but writes the reports under `results/phase2`.

## Phase 2 C seed-42 file format

Files in `results/phase2/C/seed_42`:

| File | Bytes |
|---|---:|
| `config.json` | 2,029 |
| `git_commit.txt` | 42 |
| `loss_curves.csv` | 3,365 |
| `loss_curves.png` | 74,967 |
| `metrics.csv` | 26,822 |
| `run.log` | 2,340 |
| `transform_stats.json` | 967 |
| `validation_predictions.csv` | 23,711,509 |

`metrics.csv` columns:

```csv
variant,ablation,weather_mode,split,source,subset,scope,station_id,horizon_step,month,mae_ug_m3,rmse_ug_m3,r2,count
```

Its first row is the validation overall model result:

```csv
C,none,oracle future weather (ERA5 actuals),validation,model,all_valid,overall,,,,5.339840019920079,8.689664545668013,0.4660411552679594,161835
```

`loss_curves.csv` columns:

```csv
epoch,train_loss,val_loss,learning_rate,train_forecast_loss,val_forecast_loss,train_weather_loss,val_weather_loss,weather_mode
```

The summary files directly under `results/phase2` are
`extra_metrics.csv`, `extra_metrics.md`, `extra_metrics_bootstrap.csv`,
`summary.csv`, `summary.md`, and `validation_seed_metrics.csv`.
`validation_seed_metrics.csv` contains the seed aggregate mean/std columns
(`count_mean`, `count_std`, `mae_mean`, `mae_std`, `rmse_mean`, `rmse_std`,
`r2_mean`, `r2_std`).

## Current Phase 3 outputs

The existing D/F seed directories have `best.pt`, `last.pt`, `config.json`,
`run_log.json`, and `validation_predictions.csv`. D/F seed 42 also contains a
`smoke_cuda` subdirectory with those same output types. The seed directories
do not contain `metrics.csv`, `loss_curves.csv`, or `loss_curves.png`.

The root `results/phase3` also contains the existing aggregate CSV/Markdown,
the regression-A seed-42 output, and validation figures. The horizon-1
timeseries PNG is about 1.55 MB; the other four PNGs are each under 320 KB.

### Phase 2 timestamp check

The commit named “Freeze Phase 2 A/B/C results and decision log” is
`6134346`, dated `2026-11-15T21:56:10+05:00` (`16:56:10Z`). By filesystem
mtime, the requested assertion that neither Phase 2 directory has newer
files is **not confirmed**:

| Directory | Files | Newer than that commit timestamp | Newest file mtime UTC |
|---|---:|---:|---|
| `results/phase2` | 213 | 213 | `2026-11-15T17:47:05.114Z` |
| `results/phase2_weather` | 48 | 48 | `2026-11-15T17:47:05.790Z` |

These directories were only inspected; their contents were not changed.

## Minimal output-only patch proposal

1. In `src/engine/phase3_pipeline.py`, serialize the `history` returned by
   `fit()` to `loss_curves.csv` and plot its train/validation loss columns to
   `loss_curves.png`. Optionally mark `best_epoch`. No model/training
   parameters or `fit()` invocation need to change.
2. After validation metrics are computed, build `metrics.csv` rows from the
   existing validation arrays and the existing metric helpers. Use the Phase 2
   column order:

   ```text
   variant,ablation,weather_mode,split,source,subset,scope,station_id,horizon_step,month,mae_ug_m3,rmse_ug_m3,r2,count
   ```

   Include overall, station, and horizon scopes and the paired baseline
   subsets. Keep all rows validation-only.
3. No change appears necessary in `scripts/aggregate_phase3.py`; it already
   aggregates saved validation predictions.

The following are proposed commands only; they were not run. They move the
old D/F trees and aggregate files aside before the runner is invoked:

```powershell
$archive = 'results\phase3\prior_runs_20261116_0114'
New-Item -ItemType Directory -Path $archive
Move-Item -LiteralPath 'results\phase3\D' -Destination "$archive\D"
Move-Item -LiteralPath 'results\phase3\F' -Destination "$archive\F"
Move-Item -LiteralPath 'results\phase3\seed_aggregates.csv' -Destination $archive
Move-Item -LiteralPath 'results\phase3\seed_aggregates.md' -Destination $archive

.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant D --device cuda --seed 42
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant D --device cuda --seed 43
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant D --device cuda --seed 44
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant F --device cuda --seed 42
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant F --device cuda --seed 43
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant F --device cuda --seed 44

.\.venv\Scripts\python.exe scripts\aggregate_phase3.py
```

## Reproduction risks

- The known committed change after the D/F runs is figure/reporting code only;
  D/F model, training, and dataset code is unchanged.
- The train/validation input file mtimes predate the D/F runs, but mtimes alone
  cannot prove file contents were unchanged.
- The run logs record `dirty_worktree: true`; they do not capture the dirty
  diff. This limits certainty about the exact workspace state used.
- Seeds and cuDNN deterministic mode are set, but exact CUDA results can still
  vary with GPU, driver, library, or nondeterministic kernel behavior.

