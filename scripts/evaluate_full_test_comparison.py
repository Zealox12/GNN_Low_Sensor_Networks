import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CHECKPOINT_DIR, DATA_DIR, RESULTS_DIR
from scripts.evaluate_baselines import make_predictions
from src.engine.handoff_dataset import HandoffDataset
from src.engine.target_transforms import inverse_transform, load_target_transform
from src.models.wind_gated_stgnn import WindGatedSTGNN


MODEL_CHECKPOINTS = {
    "3 full ST-GNN": ("wind_gated_stgnn.pt", "huber"),
    "4 no-graph": ("no_graph.pt", "huber"),
    "5 no temporal attention": ("ablation_no_attention.pt", "huber"),
    "6 no future weather": ("ablation_no_future_meteo.pt", "huber"),
    "7 MSE instead of Huber": ("ablation_full_mse.pt", "mse"),
}


def metrics(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    error = prediction[valid].astype(np.float64) - target[valid].astype(np.float64)
    if error.size == 0:
        raise ValueError("Cannot calculate metrics without valid targets")
    return float(np.abs(error).mean()), float(np.sqrt(np.square(error).mean()))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty result file: {path}")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Legacy unrestricted test evaluation is disabled."
    )
    parser.error(
        "Test evaluation is locked during development. After creating "
        "results/LOCKED_CONFIG.json and receiving approval, use "
        "scripts/run_final_test.py."
    )

    parser = argparse.ArgumentParser(
        description="Evaluate all saved best-validation models on the full masked test set."
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "full_test_comparison")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )

    split_dir = args.data_dir / "test"
    x = np.load(split_dir / "X_history.npy", mmap_mode="r")
    target = np.load(split_dir / "Y_target_raw.npy", mmap_mode="r")
    mask = np.load(split_dir / "Y_mask.npy", mmap_mode="r")
    if target.shape != mask.shape or x.shape != (target.shape[0], 24, target.shape[2], 7):
        raise ValueError(f"Unexpected test shapes: X={x.shape}, Y={target.shape}, mask={mask.shape}")
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("Y_mask must contain only 0/1 values")
    valid = (mask == 1) & np.isfinite(target)
    if not np.array_equal(mask == 1, np.isfinite(target)):
        raise ValueError("Y_target_raw finite entries do not match Y_mask == 1")

    variant, mean, std = load_target_transform(args.data_dir)
    train_target = np.load(args.data_dir / "train" / "Y_target_raw.npy", mmap_mode="r")
    train_mask = np.load(args.data_dir / "train" / "Y_mask.npy", mmap_mode="r")
    train_valid = (train_mask == 1) & np.isfinite(train_target)
    train_target_mean = float(train_target[train_valid].mean())
    baseline_predictions = make_predictions(
        x, mean, std, train_target_mean, variant=variant
    )

    predictions: dict[str, np.ndarray] = {
        "1 last-value baseline": baseline_predictions["last_value"],
        "2 same-hour-yesterday baseline": baseline_predictions["same_hour_yesterday"],
    }
    weather_modes = {
        name: "baseline (weather unused)" for name in predictions
    }
    provenance: dict[str, dict[str, object]] = {}
    test_dataset = HandoffDataset(args.data_dir, "test")
    if len(test_dataset) != target.shape[0]:
        raise ValueError(
            f"Dataset loader returned {len(test_dataset)} test samples, "
            f"but arrays contain {target.shape[0]}"
        )
    loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    for display_name, (filename, expected_loss) in MODEL_CHECKPOINTS.items():
        checkpoint_path = args.checkpoint_dir / filename
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Required best-validation checkpoint not found: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("loss_name") != expected_loss:
            raise ValueError(
                f"{checkpoint_path.name} records loss={checkpoint.get('loss_name')!r}, "
                f"expected {expected_loss!r}"
            )
        model = WindGatedSTGNN.from_config(checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        batch_predictions: list[np.ndarray] = []
        with torch.no_grad():
            for features, adjacency, future_meteo, _, _ in loader:
                model_meteo = None if model.use_weather_lstm else future_meteo.to(device)
                output = model(
                    features.to(device), adjacency.to(device), model_meteo
                )
                batch_predictions.append(output.cpu().numpy())
        prediction = inverse_transform(
            np.concatenate(batch_predictions, axis=0), variant, mean, std
        )
        if prediction.shape != target.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid prediction output from {checkpoint_path.name}")
        predictions[display_name] = prediction
        weather_modes[display_name] = checkpoint.get(
            "weather_mode",
            "predicted future weather (weather LSTM)"
            if checkpoint["model_config"].get("use_weather_lstm", False)
            else "oracle future weather (ERA5 actuals)",
        )
        provenance[display_name] = {
            "run": checkpoint_path.name,
            "seed": checkpoint["seed"],
            "best_epoch": checkpoint["epoch"],
            "val_loss": checkpoint["val_loss"],
            "loss": checkpoint["loss_name"],
            "weather_mode": weather_modes[display_name],
        }

    stations_path = args.data_dir / "stations_selected.csv"
    if not stations_path.is_file():
        stations_path = args.data_dir / "meta" / "stations_selected.csv"
    station_rows = list(csv.DictReader(stations_path.open(encoding="utf-8")))
    station_metrics: list[dict[str, object]] = []
    horizon_metrics: list[dict[str, object]] = []
    high_metrics: list[dict[str, object]] = []
    main_rows: list[dict[str, object]] = []

    for name, prediction in predictions.items():
        mae, rmse = metrics(prediction, target, valid)
        run_info = provenance.get(name, {})
        main_rows.append({
            "model": name,
            "mae": mae,
            "rmse": rmse,
            "best_epoch": run_info.get("best_epoch", "N/A"),
            "val_loss": run_info.get("val_loss", "N/A"),
            "run": run_info.get("run", "deterministic baseline"),
            "seed": run_info.get("seed", "N/A"),
            "weather_mode": weather_modes[name],
        })

        for station_index, station in enumerate(station_rows):
            station_valid = valid[:, :, station_index]
            station_mae, station_rmse = metrics(
                prediction[:, :, station_index], target[:, :, station_index], station_valid
            )
            station_metrics.append({
                "model": name,
                "weather_mode": weather_modes[name],
                "station": f"S{station_index + 1}",
                "station_id": station["station_id"],
                "mae": station_mae,
                "rmse": station_rmse,
            })

        for hour in (1, 6, 12, 24):
            hour_mae, _ = metrics(prediction[:, hour - 1], target[:, hour - 1], valid[:, hour - 1])
            horizon_metrics.append(
                {
                    "model": name,
                    "weather_mode": weather_modes[name],
                    "horizon": hour,
                    "mae": hour_mae,
                }
            )

        if name in {
            "1 last-value baseline",
            "2 same-hour-yesterday baseline",
            "3 full ST-GNN",
            "4 no-graph",
        }:
            above_50 = valid & (target > 50)
            high_mae, high_rmse = metrics(prediction, target, above_50)
            high_metrics.append({
                "model": name,
                "weather_mode": weather_modes[name],
                "target_count": int(above_50.sum()),
                "mae": high_mae,
                "rmse": high_rmse,
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "overall.csv", main_rows)
    write_csv(args.output_dir / "by_station.csv", station_metrics)
    write_csv(args.output_dir / "by_horizon.csv", horizon_metrics)
    write_csv(args.output_dir / "above_50.csv", high_metrics)

    print(f"Test samples: {target.shape[0]}; observed targets (Y_mask == 1): {int(valid.sum())}")
    print(f"Device: {device}")
    print("\nOverall test metrics (raw PM2.5, ug/m3)")
    print("| Model | MAE | RMSE | Best epoch | Validation loss | Run / seed |")
    print("|---|---:|---:|---:|---:|---|")
    for row in main_rows:
        source = (
            f"{row['run']} / seed {row['seed']}"
            if row["seed"] != "N/A"
            else str(row["run"])
        )
        val_loss = f"{float(row['val_loss']):.6f}" if row["val_loss"] != "N/A" else "N/A"
        print(
            f"| {row['model']} | {float(row['mae']):.3f} | {float(row['rmse']):.3f} "
            f"| {row['best_epoch']} | {val_loss} | {source} |"
        )

    print("\nLaTeX main table (MAE/RMSE, ug/m3)")
    print(r"\begin{tabular}{lrr}")
    print(r"\hline")
    print(r"Model & MAE & RMSE \\")
    print(r"\hline")
    for row in main_rows:
        print(f"{row['model']} & {float(row['mae']):.3f} & {float(row['rmse']):.3f} " + r"\\")
    print(r"\hline")
    print(r"\end{tabular}")

    print("\nPer-station metrics (MAE / RMSE, ug/m3; S1-S5 map to the station IDs shown)")
    print("| Model | S1 | S2 | S3 | S4 | S5 |")
    print("|---|---:|---:|---:|---:|---:|")
    station_ids = [station["station_id"] for station in station_rows]
    for name in predictions:
        cells = []
        for index, station_id in enumerate(station_ids):
            item = next(row for row in station_metrics if row["model"] == name and row["station_id"] == station_id)
            cells.append(f"{item['mae']:.3f} / {item['rmse']:.3f}")
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("Station IDs: " + ", ".join(f"S{i + 1}={station_id}" for i, station_id in enumerate(station_ids)))

    print("\nMAE by forecast horizon (ug/m3)")
    print("| Model | h=1 | h=6 | h=12 | h=24 |")
    print("|---|---:|---:|---:|---:|")
    for name in predictions:
        values = [
            next(row["mae"] for row in horizon_metrics if row["model"] == name and row["horizon"] == hour)
            for hour in (1, 6, 12, 24)
        ]
        print(f"| {name} | " + " | ".join(f"{value:.3f}" for value in values) + " |")

    print("\nTargets above 50 ug/m3")
    print("| Model | Target count | MAE | RMSE |")
    print("|---|---:|---:|---:|")
    for row in high_metrics:
        print(f"| {row['model']} | {row['target_count']} | {row['mae']:.3f} | {row['rmse']:.3f} |")
    print(f"\nSaved CSVs to: {args.output_dir}")


if __name__ == "__main__":
    main()
