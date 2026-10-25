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

Build the three dataset variants independently from the checked-in raw station-hour table and selected station list:

```powershell
python scripts/build_variants.py
```

The builder writes to `data/processed_v2/` first and verifies its arrays against each original variant before the data is promoted. Each variant gets its own observed-only training statistics, fit interval, metadata, and outputs. Historical inputs use causal forward-fill for at most six consecutive missing hours; leading and longer gaps become zero in normalized feature space and are marked in `imputed_flag`. Missing PM2.5 targets remain NaN and are excluded by the masked loss.

Variant C deliberately uses different target transforms by split: training PM2.5 targets are clipped at the training-only `Q3 + 3*IQR` threshold, then `log1p` transformed and standardized. Validation and test targets are not clipped; they use `log1p` with the same training-fitted mean and standard deviation. Therefore early stopping evaluates masked Huber loss in the un-clipped log1p validation target space, standardized with the training statistics. This difference is recorded in each variant's `metadata.json`.

Run a small-subset fit diagnostic, then train on the full chronological training set:

```powershell
python scripts/train_model.py --variant A --overfit-samples 64 --epochs 100 --device auto
python scripts/train_model.py --variant A --epochs 60 --batch-size 32 --patience 10 --device auto
```

Training uses AdamW, gradient clipping, ReduceLROnPlateau, masked Huber loss, and early stopping on validation Huber. The best checkpoint is `artifacts/checkpoints/wind_gated_stgnn.pt`; training history is saved under `results/`.

Train B and C independently by selecting their variant:

```powershell
python scripts/train_model.py --variant B --epochs 60 --batch-size 32 --patience 10 --device auto
python scripts/train_model.py --variant C --epochs 60 --batch-size 32 --patience 10 --device auto
```

The model selection validation loss is computed on standardized `Y_target`; for C this is the un-clipped log1p validation space described above. Development runs use train and validation only. The provided `Future_Meteo` uses ERA5 actuals as a perfect-forecast proxy, so oracle-weather results are optimistic compared with operational forecasts.

By default, training uses the oracle `Future_Meteo` arrays; checkpoints and metric CSVs label this mode as `oracle future weather (ERA5 actuals)`. To train the optional weather-prediction branch, use `--use-weather-lstm`. Its LSTM consumes only temperature and humidity from `X_history`, autoregressively predicts the 24 future steps, and supplies those predictions to the PM2.5 decoder and fusion head. A weighted auxiliary MSE loss trains the weather predictions against `Future_Meteo`; set its weight with `--weather-loss-weight` (default `1.0`). Development validation forecasts use predicted weather only; actual future weather is used only as the auxiliary training/validation target and never as model input. The validation early-stopping objective is PM2.5 masked loss plus the weighted auxiliary weather MSE.

### Blind test protocol

The test split is locked during development. Training, baseline evaluation, prediction, and plotting paths accept only train/validation; the dataset loader rejects test access unless the final-test runner explicitly opts in. The legacy unrestricted test evaluators and figure generator are disabled.

Development baseline and distribution analysis reads only `data/processed/stages/stage1_raw_pre_test.csv`, a verified extract ending immediately before the test boundary. The complete `stage1_raw_with_nan.csv` source is reserved for `scripts/run_final_test.py`; do not use it for development metrics or figures.

After the validation review and variant approval, create `results/LOCKED_CONFIG.json` yourself. The final-test runner requires this file, checks its settings against each checkpoint's saved run config, and refuses a second execution. Example schema:

```json
{
  "variant": "C",
  "seeds": [42, 43, 44],
  "settings": {
    "device": "cuda",
    "batch_size": 32,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "grad_clip": 1.0,
    "patience": 10,
    "huber_delta": 1.0,
    "weather_loss_weight": 1.0,
    "use_weather_lstm": false
  },
  "checkpoints": {
    "42": "results/phase2/C/seed_42/best.pt",
    "43": "results/phase2/C/seed_43/best.pt",
    "44": "results/phase2/C/seed_44/best.pt"
  }
}
```

Do not create this file until the validation decisions are approved. Only then, and after explicit instruction, run `.\.venv\Scripts\python.exe scripts\run_final_test.py`.

## Phase 2 Controlled Runs

Use the repository virtual environment. First run the required one-epoch smoke test on variant A on CUDA. The separate parity command compares identical initial weights on one validation batch:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode smoke --variant A --device cuda --seed 42 --epochs 1 --batch-size 32 --learning-rate 0.001 --patience 10 --smoke-tag committed
.\.venv\Scripts\python.exe scripts\check_device_parity.py --variant A --seed 42 --output results\phase2\A\seed_42\smoke\cuda_committed\device_parity.json
```

The smoke run uses validation only. The untrained CPU/CUDA validation-batch predictions must agree within `1e-4` absolute error in standardized units. Proceed only if the parity check passes. The smoke log records its device and metrics; compare validation loss with the earlier CPU smoke result before proceeding. Then run each oracle-weather variant with the same settings and seeds 42, 43, and 44:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant A --device cuda --seed 42 --epochs 60 --batch-size 32 --learning-rate 0.001 --patience 10
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant A --device cuda --seed 43 --epochs 60 --batch-size 32 --learning-rate 0.001 --patience 10
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant A --device cuda --seed 44 --epochs 60 --batch-size 32 --learning-rate 0.001 --patience 10
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant B --device cuda --seed 42 --epochs 60 --batch-size 32 --learning-rate 0.001 --patience 10
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant B --device cuda --seed 43 --epochs 60 --batch-size 32 --learning-rate 0.001 --patience 10
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant B --device cuda --seed 44 --epochs 60 --batch-size 32 --learning-rate 0.001 --patience 10
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant C --device cuda --seed 42 --epochs 60 --batch-size 32 --learning-rate 0.001 --patience 10
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant C --device cuda --seed 43 --epochs 60 --batch-size 32 --learning-rate 0.001 --patience 10
.\.venv\Scripts\python.exe scripts\run_phase2.py --mode main --variant C --device cuda --seed 44 --epochs 60 --batch-size 32 --learning-rate 0.001 --patience 10
```

The fixed settings are AdamW weight decay `1e-4`, gradient clipping `1.0`, masked Huber delta `1.0`, and weather loss weight `1.0`. Training and validation loss curves are in standardized target space; saved forecast and baseline metrics use masked-valid validation targets. Main outputs go to `results/phase2/<variant>/seed_<n>/`. Review the seed-averaged validation results before selecting a variant or starting an ablation.

Each run records overall, per-station, per-horizon, and per-month validation metrics. `results/phase2/validation_seed_metrics.csv` summarizes the seed mean and sample standard deviation for each scope; `summary.md` reports whether the leading validation MAE gap exceeds the winning variant's seed standard deviation. `results/DECISION_LOG.md` records the validation evidence and settings for each run. These reports do not select a variant automatically.

CUDA run logs and loss-curve CSVs also record current and peak allocated GPU memory after each epoch; the CUDA allocator cache is cleared when each run exits. Use `--run-tag <safe_suffix>` for a fresh ablation output folder when preserving a failed attempt.

Run controlled component/loss ablations:

```powershell
python scripts/run_ablations.py --variant A --device cuda
```

This compares no graph, no temporal attention, no future weather, and MSE in place of Huber. Each checkpoint is selected on validation.
Repeat the command for variants B and C only after reviewing all three main runs and approving the ablations.

To prevent a station with a long raw PM2.5 outage from sending stale values to downwind neighbors, create a strict train-scaled graph variant with an outgoing-edge cutoff:

```powershell
python scripts/apply_stale_sensor_edge_cutoff.py --max-stale-hours 12
```

Use `--max-stale-hours 6` for the stricter alternative. By default, outputs are written to `data/processed/handoff_t0_strict_gap12/` or `handoff_t0_strict_gap6/`. The utility uses consecutive missing streaks from `data/processed/stages/stage1_raw_with_nan.csv` and zeros only `A[source, :]` when the streak is greater than the cap. It leaves non-graph arrays unchanged; GAT-added self-loops remain active. Train each generated variant and select by validation metrics. Test evaluation is reserved for the locked final-test command.

## Inference

The inference command consumes prepared NumPy arrays for the most recent 24 hours and the next 24-hour weather forecast. Each array can be shaped with or without a leading batch dimension:

- `X_history.npy`: `(24,5,7)`, with train-normalized PM2.5/weather, sin/cos wind direction, and imputed flag.
- `Wind_Graphs.npy`: `(24,5,5)`, directed adjacency in the saved source-to-target convention.
- `Future_Meteo.npy`: `(24,5,2)`, train-normalized temperature and humidity forecast.

```powershell
python scripts/predict.py --input-dir path\to\latest_window --start-time 2026-10-05T00:00:00Z --output predictions.csv --device auto
```

The output has 120 rows: 24 forecast hours for each of five station IDs, in raw µg/m³. OpenAQ/Open-Meteo live fetching and API credential setup are not included; prepare those three arrays upstream using the same normalization and graph convention.
