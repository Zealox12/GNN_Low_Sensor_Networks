# Project Report — Wind-Gated STGNN Boilerplate

Summary of work completed
- Scaffolded a PyTorch Geometric (PyG) spatiotemporal GNN pipeline that implements a wind-gated dynamic graph prior. The code is set up to run immediately on randomized dummy data (20–52 nodes style) so engineering plumbing can be validated before real data arrives.
- Added training and evaluation plumbing, MC-dropout UQ, a stress-test that simulates sensor dropout, and a plotting utility.

Files added (paths)
- `src/models/wind_gated_stgnn.py` — Model implementing dynamic edge construction (azimuth calculations), GAT layers, Bi-LSTM encoder, GRU decoder, and FC fusion with meteorology.
- `src/engine/dataset_dummy.py` — Dummy dataset producing randomized sequences and static node coordinates.
- `src/engine/trainer.py` — Trainer class with `train_epoch`, validation metrics, Huber loss, Adam optimizer, and validation-loss early stopping.
- `src/engine/uq.py` — MC-dropout UQ helper: `mc_dropout_predict`.
- `src/engine/stress_test.py` — Sensor-dropout stress-test harness that masks nodes and reports MAE and predictive variance.
- `src/engine/plotting.py` — Small plotting helper that writes `predictions.png`.
- `scripts/train_model.py` — CLI runner for 24-hour-lookback training on dummy data until real tensors are connected.
- `scripts/run_stress_and_plot.py` — Run sensor-dropout experiment + generate `predictions.png`.
- `README.md` / `ARCHITECTURE.md` — Installation, run instructions, architecture overview.

What the code does (detailed)

1) Data generation / input shapes
- `x_seq`: `[batch, seq_len, N, in_features]` — historical node features (e.g., past PM2.5 + local meteorology).
- `node_coords`: `[N, 2]` — latitude and longitude in radians for each station.
- `wind_dir_seq`: `[batch, seq_len]` or `[batch, seq_len, N]` — hourly wind direction (degrees) driving the dynamic edge gating.
- `meteo_forecast`: `[batch, N, meteo_dim]` — forecasted weather inputs (provided by Person 1 upstream; the model does not predict meteorology).

2) Dynamic graph construction (physics prior)
- For each time `t`, `construct_dynamic_edges(node_coords, wind_dir_t)` computes azimuth angles between every pair of nodes (Wang et al. Eq.10-22).
- An edge from node `i -> j` is created if the angle between the azimuth `beta_{i,j}` and the wind direction `alpha_t` satisfies `|beta - alpha| < 90°` (wind blows from i toward j).
- The function returns `edge_index` in PyG format `[2, E]` and `edge_attr` `[E, 1]` (simple gate weight of 1 in this boilerplate).

3) Spatial module
- At each time step, node features for that hour are passed through two GATConv layers that accept `edge_attr`. The GAT aggregates neighbors according to learned attention but under the physical gating of the wind-based edges.

4) Temporal module
- Spatial node embeddings across the lookback window are stacked per node and fed to a Bi-LSTM encoder (bidirectional). The encoder outputs are decoded by a GRU to produce a final node embedding.

5) Fusion & output
- The decoder output is concatenated with the provided `meteo_forecast` (no weather sub-network per project decision) and passed through a final `Linear` layer to predict the AQI for each node and horizon.

6) Training & evaluation
- `Trainer.train_epoch()` runs batches, computes Huber loss between the scalar predicted value and the synthetic target, and optimizes with Adam (lr=1e-5).
- `Trainer.validate()` computes validation Huber loss, MAE, RMSE, R2, and threshold metrics (TPR, FAR, FPR) for a 100 micrograms/m3 extreme-event threshold.
- `Trainer.fit()` trains for up to 200 epochs and stops after 5 epochs without validation-loss improvement, restoring the best validation checkpoint.

7) Uncertainty Quantification (UQ)
- MC-dropout is implemented in `src/engine/uq.py` as repeated stochastic forward passes with `model.train()` to enable dropout. It returns predictive mean and variance.
- The stress-test harness uses MC-dropout to show how predictive variance and MAE change when random subsets of nodes are masked (simulating sensor dropout).

How to produce a Word `.docx` or PDF
- The repository contains `docs/PROJECT_REPORT.md` (this file). To generate a Word document locally, install `python-docx` and run `scripts/generate_report_docx.py` (see README). To get a PDF, convert the `.docx` via Microsoft Word or `pandoc`.

Notes, limitations & next steps
- Current model is a plumbing/prototyping scaffold (works on dummy data). It needs real, preprocessed tensors from Person 1 to produce meaningful results.
- The angle-based directed graph is implemented; a Cartesian baseline comparison is not yet implemented.
- Data collection and preprocessing are not yet implemented. Future data pulls must preserve raw API responses separately from processed tensors and must use lead-time weather forecasts rather than future observed weather values.
- UQ currently uses MC-dropout only; consider ensembles and calibration for better uncertainty estimates.
- Stress-test is synthetic; next integrate real missingness patterns (contiguous outages, seasonal gaps).

Contact / action items
- If you want a `.docx` generated here, run: `pip install python-docx` then `python scripts/generate_report_docx.py` (script will save `PROJECT_REPORT.docx`).
