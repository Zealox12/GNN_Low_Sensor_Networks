# Phase 3 report 2 — what changed

## Summary and verified data facts

The new D/F path reads continuous train and validation arrays only, then builds
24-hour history / 24-hour forecast windows with stride 1 inside each split.
For a split of length `T`, it creates `max(T - 47, 0)` windows. The test split
was not opened, indexed, plotted, or reported.

| Variant | Split | Windows | `Y_mask` valid target cells | Same-hour-yesterday cells | Last-history-hour cells |
|---|---|---:|---:|---:|---:|
| D | train | 6,605 | 618,695 | 591,386 | 599,146 |
| D | validation | 1,379 | 161,835 | 158,683 | 159,173 |
| F | train | 6,605 | 618,695 | 591,386 | 599,146 |
| F | validation | 1,379 | 161,835 | 158,683 | 159,173 |
| C, existing pre-windowed data | train | 6,605 | 618,695 | — | — |
| C, existing pre-windowed data | validation | 1,379 | 161,835 | — | — |

`check_phase3_datasets.py` now asserts C's windowed `Y_mask` is exactly equal
to D's windowed `M_mask`. There were **zero differing entries** in train
(792,600 entries) and validation (165,480 entries). Thus, with these local
arrays C and D are scored on the same target cells. Their input handling still
differs: A/B/C use causal forward-fill plus an imputed flag, while D/F leave
missing PM2.5 un-imputed and use zero-fill plus a mask. D and F were kept out
of `scripts/build_variants.py` because they use continuous per-split arrays,
not the builder's pre-windowed format—not because their masks differ.

### Persistence definitions and counts

`ContinuousWindowDataset.__getitem__` computes persistence values from raw
PM2.5 arrays; it does not save them to disk:

- For horizon index `h = 0..23`,
  `Y_persistence_raw[h] = PM25_raw[t+h]`.
- `Persistence_mask[h] = M_mask[t+h] * M_mask[t+24+h]`. The value is scored
  only if both the same-hour-yesterday cell and forecast target are observed.
- Last-observed persistence uses the raw PM2.5 value at the final history hour,
  `PM25_raw[t+23]`, repeated over the forecast horizon. If that station's final
  history hour is missing, its baseline is undefined; there is no fallback to
  an earlier observation. Its availability mask is the final-history mask
  multiplied by `Y_mask`.
- Training loss and primary validation metrics use `Y_mask` only. Persistence
  masks are used for their baseline metrics and for re-scoring the model on the
  matching available-cell subsets.

The table above gives the per-split counts for the primary target, same-hour
yesterday baseline and matched model subset, and last-history-hour baseline
and matched model subset. In particular, D/F validation has 161,835 primary
target cells; the same-hour-yesterday baseline and matched model subset each
have 158,683 cells; the last-history-hour baseline and matched model subset
each have 159,173 cells.

For comparison, existing C seed-42 `metrics.csv` records 161,835 primary
cells, 158,683 model/baseline cells for `yesterday_observed`, and 161,835
model/baseline cells for `persistence_available`. The existing A/B/C
last-observed baseline can search backward through raw observations; D/F's
new persistence definition intentionally does not fall back when the last
history hour is missing. A/B/C baseline behavior was not changed.

## F graph construction and equivalence

F graphs are rebuilt from `Wind_UV` and the station coordinates using the
existing `scripts/build_variants.py::reconstruct_wind_graphs` rule: convert
the vector to wind-toward direction, connect a source to a target when the
target bearing is within ±45 degrees, and add self-loops. A zero vector has no
recoverable direction, so the rebuilt graph for that source contains only its
self-loop.

The train/validation graph comparison checked 201,950 adjacency entries:
201,948 identical (**0.9999900966 identical fraction**), 2 mismatches, and
both mismatches were at zero wind speed. There were 0 nonzero-speed
mismatches. By split:

| Split | Entries | Identical fraction | Mismatches | Mismatches at zero wind |
|---|---:|---:|---:|---:|
| train | 166,300 | 0.9999879735 | 2 | 2 |
| validation | 35,650 | 1.0000000000 | 0 | 0 |

The two train mismatches are explained by direction loss in zero-valued UV
vectors; this limitation is retained in the graph audit output and the F
runner refuses to proceed if any nonzero-wind mismatch is found. No F training
was run.

## Files added or modified

| File | Reason |
|---|---|
| [config.py](../config.py) | Added D/F data-directory mappings and a per-variant channel map; A/B/C defaults remain unchanged. |
| [src/engine/continuous_dataset.py](../src/engine/continuous_dataset.py) | Added the split-guarded D/F `torch.utils.data.Dataset`, continuous windowing, raw labels, persistence fields, and F graph reconstruction. |
| [src/engine/phase3_pipeline.py](../src/engine/phase3_pipeline.py) | Added the D/F-only runner, train/validation metrics, run log, output routing, and F graph gate. |
| [scripts/run_phase2.py](../scripts/run_phase2.py) | Added D/F CLI choices and dispatch; added an opt-in isolated output root for the A regression check, which skips auxiliary raw baselines unavailable in this checkout. |
| [src/models/wind_gated_stgnn.py](../src/models/wind_gated_stgnn.py) | Parameterized model input width to accept 7 or 11 channels, defaulting to 7. |
| [src/engine/training.py](../src/engine/training.py) | Saved the actual model input width in checkpoints; it remains 7 for A/B/C. |
| [src/engine/target_transforms.py](../src/engine/target_transforms.py) | Added D/F metadata loading and the C-style inverse transform without inverse clipping. |
| [scripts/check_phase3_datasets.py](../scripts/check_phase3_datasets.py) | Added printed window/cell counts, permanent C/D mask equality assertions, and D/F graph audit. |
| [scripts/aggregate_phase3.py](../scripts/aggregate_phase3.py) | Added validation-only seed aggregation to CSV/Markdown and a Phase 2 MAE reproduction check. |
| [scripts/rescore_c_on_d_mask.py](../scripts/rescore_c_on_d_mask.py) | Added C/D mask and saved-metric identity verification; this is not a fairness correction. |
| [tests/test_continuous_dataset.py](../tests/test_continuous_dataset.py) | Added window boundary, shape, raw persistence, missing-last-hour, and graph tests. |
| [tests/test_phase3_pipeline.py](../tests/test_phase3_pipeline.py) | Added a no-training test for primary and persistence-subset metric counts. |
| [tests/test_phase2_metrics.py](../tests/test_phase2_metrics.py) | Verifies model-config defaults stay at seven channels while eleven is selectable, and that isolated evaluation can skip unavailable auxiliary raw baselines. |
| [tests/test_target_transforms.py](../tests/test_target_transforms.py) | Covers D/F inverse transformation and no inverse clipping while preserving A/B/C cases. |
| [tests/test_wind_gated_stgnn.py](../tests/test_wind_gated_stgnn.py) | Covers an 11-channel forward pass. |
| [docs/phase3_report_1_current_state.md](phase3_report_1_current_state.md) | Added and committed before implementation as the requested current-state inventory. |
| [docs/phase3_report_2_changes.md](phase3_report_2_changes.md) | This post-change implementation and verification report. |

## Shared-code changes and A/B/C compatibility

- `config.py` adds D and F entries but leaves the A default data directory and
  global `F = 7` intact. The separate `VARIANT_CHANNELS` map is 7 for A/B/C/D
  and 11 for F.
- `scripts/run_phase2.py` adds D/F choices and exits into the separate Phase 3
  runner before the Phase 2 output path is selected. Its `model_config`
  channel argument defaults to the existing seven-channel value. A/B/C still
  use their existing data loader, output path, reporting and config defaults.
  `--output-root` is opt-in and is only for the isolated A regression run; with
  no flag, the existing A/B/C outputs and summary behavior are unchanged. On
  that opt-in path only, evaluation does not load the raw-observation
  persistence baselines; the main model metrics and predictions are still
  evaluated and written.
- `WindGatedSTGNN` still defaults to seven inputs and constructs the same
  layers for A/B/C. Its prior seven-channel input assertion now compares
  against the configured width; the added 11-channel path is used by F.
- `training.py` changes only the checkpoint's `in_features` value from a
  literal 7 to `model.in_features`. It is still 7 for all existing A/B/C
  models; losses, optimizer logic, and metric definitions were not changed.
- `target_transforms.py` adds D/F handling only. D/F use
  `expm1(z * std + mean)` without inverse clipping; the A linear path and B/C
  clipping behavior remain as before.
- `src/engine/handoff_dataset.py`, `src/engine/losses.py`,
  `src/engine/metrics_extra.py`, and `scripts/build_variants.py` were not
  modified. In particular, D/F are not added to the A/B/C variant builder.

## New outputs and examples

A completed D/F run is routed under
`results/phase3/<variant>/seed_<n>/`; the one-epoch smoke run uses a nested
`smoke_<device>` directory to keep it separate from a full seed run. A
completed run writes `config.json`, best/last checkpoints,
`validation_predictions.csv`, and `run_log.json`. The run log includes UTC
start/end times, git hash and dirty flag, mode, device, seed, architecture and
hyperparameters, channel/station counts, split window and valid-cell counts,
best epoch, training seconds, validation metrics, baseline subset metrics,
and graph-equivalence results for F. These files were not generated because
training is awaiting Stage 2 approval.

The D/F end-of-run console line reports overall MAE, RMSE, R², spatial R²
median (minimum three stations), temporal station-median R², nMAE, and valid
cell count. Four subsequent `validation_subset=...` lines print the baseline
and matching-model-subset metrics and cell counts. Output format:

```text
validation: MAE=<...> RMSE=<...> R2=<...> spatial_R2_median_min3=<...> temporal_R2_station_median=<...> nMAE=<...> valid_cells=<...>
validation_subset=same_hour_yesterday valid_cells=<...> MAE=<...> RMSE=<...> R2=<...> nMAE=<...>
```

`scripts/aggregate_phase3.py` reads only saved validation predictions, uses
sample SD (`ddof=1` via `metrics_extra.seed_mean_std`), and writes
`results/phase3/seed_aggregates.csv` and `seed_aggregates.md` when run normally.
Its `--check-phase2` mode writes nothing. That check was run and reproduced:

```text
A MAE mean=5.9184 summary=5.9184 MATCH
B MAE mean=5.3745 summary=5.3745 MATCH
C MAE mean=5.3450 summary=5.3450 MATCH
```

The output table will include MAE, RMSE, R², spatial R² median (minimum three
stations), temporal station-median R², and nMAE. The full Phase 3 aggregate
table was not generated because D/F training has not run.

`scripts/rescore_c_on_d_mask.py` verifies rather than corrects C: it matches
C validation prediction timestamps/stations to D's validation mask, requires
zero mask differences, verifies target agreement to CSV precision, and
compares its metrics to C's saved `metrics.csv`. For C seed 42 it reported:

```text
cells: C=161835, D mask=161835, differing=0
MAE=5.3398400199, RMSE=8.6896645457, R2=0.4660411553, nMAE=0.2501548740
saved C metrics match; C/D-mask metrics identical
```

The verification passed for seeds 42, 43, and 44. C CSV labels differ from D's
raw array by at most `3.0517578125e-05` due to stored float precision; the
identity comparison uses the same saved C target values and identical masks.
The CLI writes one JSON verification result beneath `results/phase3/`.

## Validation completed; training not run

Completed checks:

- Focused unit tests passed for continuous windows/persistence, Phase 3 metric
  report counts, target transforms, the Phase 2 metrics helper, and a
  no-gradient 11-channel model forward pass.
- `scripts/check_phase3_datasets.py` printed the counts above, asserted exact
  C/D train and validation mask equality, and completed the D/F graph audit.
- C/D mask/metric verification passed for C seeds 42/43/44.
- `scripts/aggregate_phase3.py --check-phase2` reproduced all three published
  Phase 2 MAE means.
- Python syntax compilation and `git diff --check` passed.

No `fit` call, training run, checkpoint generation, validation inference for
D/F, or Phase 3 output aggregation was run. The locked test split was not read.
The existing Phase 2 A seed-42 reference in
`results/phase2/A/seed_42/metrics.csv` is MAE `5.994691870534969`, RMSE
`9.091172737328888`, R² `0.4155578462998616`, count `161835`. The regression
has not been rerun; it remains a Stage 2 check with MAE tolerance ±0.02 and
exact count.

## Known limitations and open questions

- A/B/C continue to use causal forward-fill and an imputed flag. D/F do no
  PM2.5 imputation; missing normalized channel-0 values are zero and
  `M_mask`/`imputed_flag` identify missing readings.
- Zero-speed `Wind_UV` cannot encode direction. Two train adjacency entries
  therefore differ from D's graph at zero wind speed; all nonzero-speed
  entries match.
- Last-observed persistence for D/F is unavailable when the last history hour
  is missing, even if an earlier history observation exists. This differs
  from the existing A/B/C baseline behavior and is documented in the run
  log's subset counts.
- D/F training supports the fixed oracle-weather configuration and the smoke
  or main run modes. D/F ablations and the weather-prediction LSTM are not
  implemented in this path.
- Run-log values that depend on training (best epoch, training seconds, and
  validation scores) remain unverified until the user approves Stage 2.
- `data/processed/stages/stage1_raw_pre_test.csv` is absent in this checkout.
  Consequently, the isolated A regression command skips the auxiliary raw
  persistence baselines; its primary validation MAE/RMSE/R² and valid-cell
  count remain available for the requested regression comparison.

## Stage 2 commands (not run)

Run the one-epoch CPU D smoke test first:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode smoke --variant D --device cpu --seed 42
```

After that, rerun A seed 42 in an isolated output root so the untracked
`results/phase2` evidence and summary are not overwritten:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant A --device cuda --seed 42 --output-root results\phase3\regression_A
```

Compare its validation MAE with `5.994691870534969` (tolerance ±0.02) and its
valid-cell count with `161835` (exact). Because the optional `--output-root`
path skips raw-observation persistence baselines, this regression verifies
the primary model metrics only. Only if that check passes, train D and F on
seeds 42, 43, and 44:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant D --device cuda --seed 42
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant D --device cuda --seed 43
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant D --device cuda --seed 44
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant F --device cuda --seed 42
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant F --device cuda --seed 43
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant F --device cuda --seed 44
```

After those runs, produce the Phase 3 seed table with
`.\.venv\Scripts\python.exe scripts\aggregate_phase3.py`, and verify each C
seed with `.\.venv\Scripts\python.exe scripts\rescore_c_on_d_mask.py --seed 42`
(repeat for 43 and 44). Validation-only figures are also deferred until Stage
2; no figure with “test” in its filename will be created.
