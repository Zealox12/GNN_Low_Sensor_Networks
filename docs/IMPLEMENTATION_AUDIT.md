# Implementation Audit: Wind-Aware ST-GNN

**Date:** 2026-10-06  
**Scope:** Audit of the current implementation and the claims about model behavior, attention, and imputation handling.

## Summary

The core network, masked loss, Dataset/DataLoader, and basic PyG attention-weight return path are implemented and tested. A raw-missing-streak cutoff is now implemented as separate strict-data variants: stale stations lose outgoing wind edges after more than 6 or 12 consecutive raw PM2.5 missing hours. The 12-hour variant was selected over 6 hours by validation Huber and evaluated once on test. Attention visualization and explicit imputation-feature gating remain unimplemented. The no-graph result of MAE 6.254 µg/m³ came from the initial-scaler experiment; a strict-scaler no-graph comparison has not yet been run.

## Claim-by-Claim Status

| Claim or proposed step | Status | Evidence and qualification |
|---|---|---|
| End-to-end GAT → Bi-LSTM → GRU with temporal attention → weather fusion | Implemented | The master module wires the spatial GAT, temporal encoder/decoder, and future-weather fusion. Forecast shape is `(B,24,N)`. See `src/models/wind_gated_stgnn.py`, `src/models/spatial_gat.py`, `src/models/temporal_seq2seq.py`, and `src/models/fusion.py`. |
| Masked Huber safely excludes missing targets | Implemented | Targets are sanitized before error calculation and `torch.where` excludes masked entries. An all-zero mask returns zero. The toy MSE, Huber, and gradient checks are in `tests/test_fusion_losses.py`. “Missing sensor observations” is more accurate than “inactive hardware.” |
| Nine tests passed | Implemented and verified | The 9-test suite covers graph conversion, tensor shapes, attention normalization, masked losses, and finite gradients. |
| Ablations were run | Implemented, with a comparison caveat | Graph, temporal-attention, future-weather, and loss ablations were run. The no-graph MAE of 6.254 and full-model MAE of 6.651 belong to the initial-scaler run. These are not a strict-scaler comparison. See `results/ablation_metrics.csv`. |
| The model loses to same-hour-yesterday | Correct | On the strict-scaler test run, ST-GNN MAE is 7.739 µg/m³; same-hour-yesterday MAE is 4.203 µg/m³. See `results/strict_scaler/model_metrics_overall.csv`. |
| Removing GAT improved performance | True for the initial run; not established for strict scaling | Initial-scaler results show no-graph MAE 6.254 vs. full-model MAE 6.651. No no-graph ablation has yet been trained on `handoff_t0_strict`, so the effect is not confirmed under the corrected scaler protocol. |
| The graph is oversmoothing or averaging the city | Hypothesis only | This is plausible with five nodes, but current results do not establish oversmoothing. Nonuniform attention coefficients alone would not rule it out; attention should be interpreted alongside representations and ablation behavior. |
| Return PyG GAT attention weights | Implemented | `return_attention=True` returns final-layer edge indices and coefficients. A real batch previously produced edge-index shape `(2,532)` and coefficient shape `(532,2)`. These include GAT-added self-loops. |
| Plot/inspect self-loop versus neighbor attention | Not implemented | There is no saved attention visualization or analysis. Existing prediction plots show forecasts and horizon errors, not graph attention. |
| Include the imputation flag as feature seven | Implemented | It is input channel index 6 and is passed as part of each node's feature vector into the spatial GAT. |
| Explicitly downweight imputed readings in graph routing | Not implemented | No explicit gate or mask reduces a node's influence when its flag is set. There is also no counterfactual test checking whether toggling the flag changes attention. The model could learn an indirect relationship from the feature, but that behavior has not been verified. |
| Sever outgoing edges after prolonged missing PM2.5 | Implemented and compared | `scripts/apply_stale_sensor_edge_cutoff.py` creates separate `handoff_t0_strict_gap6/` and `handoff_t0_strict_gap12/` datasets from raw stage-1 missing streaks. For `A[source,target]`, it zeros the stale source row when the consecutive missing streak is greater than the threshold; GAT self-loops remain, so the station can still process itself. Non-graph arrays are unchanged. The 12-hour model won on validation MAE (7.122 vs. 7.173 µg/m³) and validation Huber (0.027728 vs. 0.028161), but its test MAE was 6.651, still worse than yesterday's 4.203. This test result is diagnostic; the threshold was selected on validation. |
| Change the wind cone from ±45° to ±30° | Not implemented | Adjacency is precomputed in the dataset using the existing ±45° cone. Changing GAT dropout does not change the graph; a narrower cone requires rebuilding adjacency arrays. |

## Recommended Next Experiments

1. Train a no-graph ablation on the strict-normalized dataset and compare it with strict full and stale-edge models. This resolves whether graph messages help under the corrected scaler protocol.
2. Save final-layer attention weights on a fixed, named sample set. Plot self-loop and neighbor weights by target station and summarize distributions across hours and samples.
3. Test imputation sensitivity by toggling the imputed-flag channel while holding all other inputs and adjacency fixed, then measure changes in attention and predictions. If the model should enforce distrust, implement an explicit feature gate and compare it against this learned-feature baseline.
4. Rebuild wind adjacency with a ±30° cone as a separate dataset variant, retrain with validation-only selection, and compare against the ±45° strict model.

## Relevant Artifacts

- Model metrics, strict run: `results/strict_scaler/model_metrics_overall.csv`
- Initial-run ablations: `results/ablation_metrics.csv`
- Strict checkpoint: `artifacts/checkpoints_strict/wind_gated_stgnn_strict.pt`
- Stale-edge checkpoints: `artifacts/checkpoints_strict/gap6/wind_gated_stgnn_gap6.pt`, `artifacts/checkpoints_strict/gap12/wind_gated_stgnn_gap12.pt`
- Stale-edge comparisons: `results/strict_scaler/gap6/`, `results/strict_scaler/gap12/`
- Existing implementation detail and full progress history: `docs/PROGRESS_REPORT.md`
