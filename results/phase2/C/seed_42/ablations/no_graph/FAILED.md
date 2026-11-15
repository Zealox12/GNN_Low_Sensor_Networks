# Failed training attempt

- Variant: C
- Ablation: no graph
- Seed: 42
- Device: CUDA
- Batch size: 32
- Status: failed; do not use the partial checkpoints for metrics or comparisons.
- Failure: CUDA out of memory during training after epoch 8 had been logged.
- Partial `best.pt` and `last.pt` are retained for audit only. The retry uses a separate output folder.
