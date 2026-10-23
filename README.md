# Karachi Wind-Aware ST-GNN

Forecast hourly PM2.5 at five Karachi stations from 24 hours of history to the next 24 hours using PyTorch and PyTorch Geometric.

## Environment

The project is configured for Python 3.11, PyTorch 2.0.1 with CUDA 11.8, and PyG 2.3.0. An NVIDIA driver supporting CUDA 11.8 or newer is required for GPU use. From an activated Windows virtual environment:

```powershell
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 torchaudio==2.0.2+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install --no-deps torch-scatter==2.1.2+pt20cu118 torch-sparse==0.6.18+pt20cu118 torch-cluster==1.6.3+pt20cu118 torch-spline-conv==1.2.2+pt20cu118 -f https://data.pyg.org/whl/torch-2.0.1+cu118.html
python -m pip install -r requirements.txt
```

Verify CUDA with `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`. Training and evaluation select CUDA automatically when available; use `--device cpu` to force CPU.

## Data And Run Order

The uploaded source handoff is kept unchanged in `data/processed/handoff/`. T0's split and circular-direction transform are reproducible:

```powershell
python scripts/prepare_handoff_t0.py
```

This writes train/val/test arrays to `data/processed/handoff_t0/`. The 48-hour gaps make the 48-hour history+target windows disjoint. Wind direction is represented by sine and cosine, making the model input feature count `F=7`. PM2.5 targets remain NaN where unobserved; masked losses exclude those entries safely.

Run a small-subset fit diagnostic, then train on the full chronological training set:

```powershell
python scripts/train_model.py --overfit-samples 64 --epochs 100 --device auto
python scripts/train_model.py --epochs 60 --batch-size 32 --patience 10 --device auto
```

Training uses AdamW, gradient clipping, ReduceLROnPlateau, masked Huber loss, and early stopping on validation Huber. The best checkpoint is `artifacts/checkpoints/wind_gated_stgnn.pt`; training history is saved under `results/`.

Evaluate validation and test once the checkpoint is selected:

```powershell
python scripts/evaluate_model.py --device auto
python scripts/evaluate_baselines.py
```

Evaluation writes overall, per-horizon, and per-station raw PM2.5 metrics (µg/m³) plus plots to `results/`. The test period is seasonally shifted (June–August 2026); use validation for model selection and do not tune against test results. The provided `Future_Meteo` uses ERA5 actuals as a perfect-forecast proxy, so those results are optimistic compared with operational forecasts.

Run controlled component/loss ablations:

```powershell
python scripts/run_ablations.py --device auto
```

This compares no graph, no temporal attention, no future weather, and MSE in place of Huber. Each checkpoint is selected on validation.

To prevent a station with a long raw PM2.5 outage from sending stale values to downwind neighbors, create a strict train-scaled graph variant with an outgoing-edge cutoff:

```powershell
python scripts/apply_stale_sensor_edge_cutoff.py --max-stale-hours 12
```

Use `--max-stale-hours 6` for the stricter alternative. By default, outputs are written to `data/processed/handoff_t0_strict_gap12/` or `handoff_t0_strict_gap6/`. The utility uses consecutive missing streaks from `data/processed/stages/stage1_raw_with_nan.csv` and zeros only `A[source, :]` when the streak is greater than the cap. It leaves non-graph arrays unchanged; GAT-added self-loops remain active. Train each generated variant and select by validation metrics before evaluating test.

## Inference

The inference command consumes prepared NumPy arrays for the most recent 24 hours and the next 24-hour weather forecast. Each array can be shaped with or without a leading batch dimension:

- `X_history.npy`: `(24,5,7)`, with train-normalized PM2.5/weather, sin/cos wind direction, and imputed flag.
- `Wind_Graphs.npy`: `(24,5,5)`, directed adjacency in the saved source-to-target convention.
- `Future_Meteo.npy`: `(24,5,2)`, train-normalized temperature and humidity forecast.

```powershell
python scripts/predict.py --input-dir path\to\latest_window --start-time 2026-10-05T00:00:00Z --output predictions.csv --device auto
```

The output has 120 rows: 24 forecast hours for each of five station IDs, in raw µg/m³. OpenAQ/Open-Meteo live fetching and API credential setup are not included; prepare those three arrays upstream using the same normalization and graph convention.

## Current Benchmark

On the untouched test split, the validation-selected ST-GNN checkpoint scored MAE `6.651` and RMSE `8.608` µg/m³. Same-hour-yesterday scored MAE `4.203` and RMSE `6.263`, so the current model does **not** beat that baseline. The no-graph ablation scored test MAE `6.254`; graph message passing did not help this run. Results are saved under `results/` and must be regenerated after changing data or model settings.