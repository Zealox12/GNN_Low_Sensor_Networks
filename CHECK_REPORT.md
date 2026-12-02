# CHECK_REPORT - read-only findings, no code changes

## RQ2 residual-head and wind-cone check - 2026-12-01 10:02 +05:00

1. **Phase 3 residual-head wiring and station mean**
   - `scripts/run_phase2.py:1191-1200` routes variants D and F to `run_phase3`; the CLI defines `--residual-head` at `scripts/run_phase2.py:1734`.
   - `src/engine/phase3_pipeline.py:714` reads the flag, and `:737` includes it in the run tag. It is included in the model config at `:950`.
   - The `fit` call at `src/engine/phase3_pipeline.py:1060-1078` passes `mask_channel_index=6`, `mask_is_missing=True`, and `station_train_mean`.
   - The train dataset is constructed with split `"train"` at `src/engine/phase3_pipeline.py:873-878`. If residual mode is enabled, `:888-896` forms `train_mask` from `train_dataset.mask > 0`, counts observed values by station, and averages `train_dataset.x_features[..., 0]` over those observed cells. Thus it uses training-split observations only, not validation/test, and is in the standardized PM2.5 target space: `scripts/build_variants.py:122-140` applies the target z-score, while `:422-430` scales feature channel 0 with the same PM2.5 statistics. D/F are not in the B/C `log1p` branch.

2. **Missing persistence anchor**
   - `persistence_anchor_from_history` at `src/engine/training.py:16-35` uses the 24-step-back source index (`:25`). With `mask_is_missing=True`, a positive mask-channel value means missing (`:30`). It selects the historical channel-0 value only when the source step is available and observed; otherwise `torch.where` selects the per-station training mean (`:31-35`). For D/F both alternatives are in the same standardized PM2.5 space as the target.

3. **Residual addition, loss, and validation**
   - `src/models/wind_gated_stgnn.py:230-232` adds `persistence_anchor` to the model output before returning it. `src/engine/training.py:132-133` passes that returned prediction to the criterion, so the residual is included before loss calculation.
   - Validation also applies it: `src/engine/phase3_pipeline.py:1117-1126` creates the anchor and calls the selected model, then collects `prediction_z` at `:1132` and inverse-transforms it at `:1142`. Thus the addition precedes inverse transformation and is present in validation predictions.

4. **Wind-cone half-angle**
   - `scripts/build_variants.py:156-157` defines `reconstruct_wind_graphs`; its inclusive half-angle cutoff is hard-coded as `45.0` at `:174`. It can be parameterized compatibly by adding an optional half-angle argument defaulting to `45.0` and using that argument in the comparison.

5. **Wind direction representation and convention**
   - **D:** `src/engine/continuous_dataset.py:158-168` loads `Wind_Graphs.npy` for non-F variants; it does not load `Wind_UV.npy` for D. The stored graph is a binary directed edge representation, not an angle. It is built from meteorological `wind_dir` at `scripts/build_variants.py:396`; `reconstruct_wind_graphs` treats that input as direction **FROM** and adds 180 degrees to obtain wind-toward direction (`scripts/build_variants.py:156-174`). D's `X_features` also encode the historical FROM direction as sine/cosine in channels 4-5 (`scripts/build_variants.py:441-443`).
   - **F:** `src/engine/continuous_dataset.py:172-178` loads `Wind_UV.npy` and reconstructs the graph. The u/v vector is east/north and points **TO**: `:56-61` obtains `direction_toward` with `atan2(u, v)`, converts to `direction_from` for the shared builder, which converts it back to toward when forming edges. F also has the same FROM-direction sine/cosine encoding in `X_features` channels 4-5 (`scripts/build_variants.py:441-443`).

Files changed: none (this file only)
