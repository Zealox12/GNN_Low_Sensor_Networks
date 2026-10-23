import argparse
import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ARTIFACT_DIR, CHECKPOINT_DIR, DATA_DIR
from src.models.wind_gated_stgnn import WindGatedSTGNN


def load_input_arrays(input_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_path = input_dir / "X_history.npy"
    adjacency_path = input_dir / "Wind_Graphs.npy"
    meteo_path = input_dir / "Future_Meteo.npy"
    x = np.load(x_path).astype(np.float32, copy=False)
    adjacency = np.load(adjacency_path).astype(np.int8, copy=False)
    future_meteo = np.load(meteo_path).astype(np.float32, copy=False)
    if x.ndim == 3:
        x = x[None]
    if adjacency.ndim == 3:
        adjacency = adjacency[None]
    if future_meteo.ndim == 3:
        future_meteo = future_meteo[None]
    if x.shape != (1, 24, 5, 7):
        raise ValueError(f"X_history must be (24,5,7) or (1,24,5,7), got {x.shape}")
    if adjacency.shape != (1, 24, 5, 5):
        raise ValueError(f"Wind_Graphs must be (24,5,5) or (1,24,5,5), got {adjacency.shape}")
    if future_meteo.shape != (1, 24, 5, 2):
        raise ValueError(f"Future_Meteo must be (24,5,2) or (1,24,5,2), got {future_meteo.shape}")
    if not np.isfinite(x).all() or not np.isfinite(future_meteo).all():
        raise ValueError("model inputs cannot contain NaN or infinity")
    return x, adjacency, future_meteo


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecast 24 hours of station PM2.5 from prepared input arrays.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "wind_gated_stgnn.pt")
    parser.add_argument("--metadata", type=Path, default=DATA_DIR / "meta" / "handoff_info.json")
    parser.add_argument("--scaler", type=Path, default=ARTIFACT_DIR / "scaler.json")
    parser.add_argument("--stations", type=Path, default=DATA_DIR / "meta" / "stations_selected.csv")
    parser.add_argument("--start-time", required=True, help="UTC ISO hour at which the 24-hour forecast begins")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )

    x, adjacency, future_meteo = load_input_arrays(args.input_dir)
    scaler = json.loads(args.scaler.read_text(encoding="utf-8"))
    station_rows = list(csv.DictReader(args.stations.open(encoding="utf-8")))
    station_ids = [row["station_id"] for row in station_rows]
    if len(station_ids) != 5:
        raise ValueError(f"expected 5 station IDs, got {len(station_ids)}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = WindGatedSTGNN(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        prediction_z = model(
            torch.from_numpy(x).to(device),
            torch.from_numpy(adjacency).to(device),
            torch.from_numpy(future_meteo).to(device),
        )
    stats = scaler["pm25"]
    prediction = prediction_z[0].cpu().numpy() * float(stats["std"]) + float(stats["mean"])
    start = datetime.fromisoformat(args.start_time.replace("Z", "+00:00"))
    rows = [
        {
            "timestamp_utc": (start + timedelta(hours=step)).isoformat().replace("+00:00", "Z"),
            "station_id": station_ids[node],
            "pm25_predicted_ug_m3": float(prediction[step, node]),
        }
        for step in range(24)
        for node in range(5)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == ".json":
        args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    else:
        with args.output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"device={device} forecast_shape={tuple(prediction.shape)} rows={len(rows)}")
    print(f"forecast_start={rows[0]['timestamp_utc']} forecast_end={rows[-5]['timestamp_utc']}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()