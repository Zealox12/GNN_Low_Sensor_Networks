import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CHECKPOINT_DIR, DATA_DIR, RESULTS_DIR
from scripts.evaluate_baselines import load_split, make_predictions, masked_metrics, write_csv
from src.engine.handoff_dataset import HandoffDataset, require_development_split
from src.engine.target_transforms import inverse_transform, load_target_transform
from src.models.wind_gated_stgnn import WindGatedSTGNN


def predict_split(
    model: WindGatedSTGNN,
    split: str,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    dataset = HandoffDataset(DATA_DIR, require_development_split(split))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    prediction_parts: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for x, adjacency, future_meteo, _, _ in loader:
            prediction = model(
                x.to(device), adjacency.to(device), future_meteo.to(device)
            )  # (B, 24, N), standardized PM2.5
            prediction_parts.append(prediction.cpu().numpy())
    result = np.concatenate(prediction_parts, axis=0)
    assert result.shape == (len(dataset), 24, 5), result.shape
    return result


def plot_test_results(
    predictions: dict[str, np.ndarray],
    target: np.ndarray,
    mask: np.ndarray,
    station_ids: list[str],
    output_dir: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(9, 4))
    markers = ("o", "s", "^", "D")
    for (name, prediction), marker in zip(predictions.items(), markers):
        horizon_mae = [
            masked_metrics(prediction[:, step], target[:, step], mask[:, step])["mae"]
            for step in range(24)
        ]
        axis.plot(np.arange(1, 25), horizon_mae, marker=marker, label=name)
    axis.set_xlabel("Forecast horizon (hours)")
    axis.set_ylabel("Masked MAE (ug/m3)")
    axis.set_xticks(np.arange(1, 25, 2))
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "ablation_mae_by_horizon.png", dpi=150)
    plt.close(fig)

    station_names = station_ids
    station_metrics = {
        name: [
            masked_metrics(prediction[:, :, station], target[:, :, station], mask[:, :, station])["mae"]
            for station in range(len(station_ids))
        ]
        for name, prediction in predictions.items()
        if name in {"full_stgnn", "no_graph"}
    }
    x = np.arange(len(station_names))
    width = 0.38
    fig, axis = plt.subplots(figsize=(10, 5))
    for offset, (name, values) in enumerate(station_metrics.items()):
        axis.bar(x + (offset - (len(station_metrics) - 1) / 2) * width, values, width, label=name)
    axis.set_xticks(x, station_names, rotation=25, ha="right")
    axis.set_ylabel("Masked MAE (ug/m3)")
    axis.set_xlabel("Station ID")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "ablation_mae_by_station.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained PM2.5 ST-GNN checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "wind_gated_stgnn.pt")
    parser.add_argument("--no-graph-checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("val", "validation"),
        default=("validation",),
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = WindGatedSTGNN(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    weather_mode = checkpoint.get(
        "weather_mode",
        "predicted future weather (weather LSTM)"
        if checkpoint["model_config"].get("use_weather_lstm", False)
        else "oracle future weather (ERA5 actuals)",
    )
    variant, mean, std = load_target_transform(args.data_dir)
    stations_path = args.data_dir / "stations_selected.csv"
    if not stations_path.is_file():
        stations_path = args.data_dir / "meta" / "stations_selected.csv"
    station_rows = list(csv.DictReader(stations_path.open(encoding="utf-8")))
    station_ids = [row["station_id"] for row in station_rows]

    overall_rows: list[dict[str, object]] = []
    horizon_rows: list[dict[str, object]] = []
    station_rows_out: list[dict[str, object]] = []
    macro_rows: list[dict[str, object]] = []
    plotted: dict[str, tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]] = {}
    no_graph_model = None
    if args.no_graph_checkpoint:
        no_graph_checkpoint = torch.load(args.no_graph_checkpoint, map_location="cpu")
        no_graph_model = WindGatedSTGNN(**no_graph_checkpoint["model_config"]).to(device)
        no_graph_model.load_state_dict(no_graph_checkpoint["model_state_dict"])

    for split in args.splits:
        x, target, mask = load_split(args.data_dir, split)
        dataset = HandoffDataset(args.data_dir, split)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        prediction_parts: list[np.ndarray] = []
        model.eval()
        with torch.no_grad():
            for x_batch, adjacency, meteo, _, _ in loader:
                model_meteo = None if model.use_weather_lstm else meteo.to(device)
                prediction_parts.append(
                    model(x_batch.to(device), adjacency.to(device), model_meteo).cpu().numpy()
                )
        prediction_z = np.concatenate(prediction_parts, axis=0)
        predictions = {
            "full_stgnn": inverse_transform(prediction_z, variant, mean, std)
        }
        if no_graph_model is not None:
            no_graph_model.eval()
            no_graph_parts: list[np.ndarray] = []
            with torch.no_grad():
                for x_batch, adjacency, meteo, _, _ in loader:
                    model_meteo = None if no_graph_model.use_weather_lstm else meteo.to(device)
                    no_graph_parts.append(
                        no_graph_model(
                            x_batch.to(device), adjacency.to(device), model_meteo
                        ).cpu().numpy()
                    )
            predictions["no_graph"] = inverse_transform(
                np.concatenate(no_graph_parts, axis=0), variant, mean, std
            )
        assert all(prediction.shape == target.shape == mask.shape for prediction in predictions.values())
        baseline_predictions = make_predictions(
            x,
            scaler_mean=mean,
            pm25_std=std,
            variant=variant,
            train_target_mean=float(
                np.load(args.data_dir / "train" / "Y_target_raw.npy", mmap_mode="r")
                    [np.load(args.data_dir / "train" / "Y_mask.npy", mmap_mode="r") > 0].mean()
            ),
        )
        predictions.update({"same_hour_yesterday": baseline_predictions["same_hour_yesterday"],
                            "last_value": baseline_predictions["last_value"]})
        plotted[split] = (predictions, target, mask)
        for name, current_prediction in predictions.items():
            overall_rows.append(
                {
                    "split": split,
                    "model": name,
                    "weather_mode": weather_mode,
                    **masked_metrics(current_prediction, target, mask),
                }
            )
            for step in range(24):
                horizon_rows.append(
                    {
                        "split": split,
                        "model": name,
                        "weather_mode": weather_mode,
                        "horizon_hour": step + 1,
                        **masked_metrics(current_prediction[:, step], target[:, step], mask[:, step]),
                    }
                )
            per_station = []
            for station_index, station_id in enumerate(station_ids):
                station_metric = masked_metrics(
                    current_prediction[:, :, station_index],
                    target[:, :, station_index],
                    mask[:, :, station_index],
                )
                per_station.append(station_metric)
                if name in {"full_stgnn", "no_graph"}:
                    station_rows_out.append(
                        {
                            "split": split,
                            "model": name,
                            "weather_mode": weather_mode,
                            "station_id": station_id,
                            **station_metric,
                        }
                    )
            macro_rows.append({
                "split": split,
                "model": name,
                "weather_mode": weather_mode,
                "mae": float(np.mean([metric["mae"] for metric in per_station])),
                "rmse": float(np.mean([metric["rmse"] for metric in per_station])),
                "r2": float(np.mean([metric["r2"] for metric in per_station])),
                "station_count": len(per_station),
            })

    args.results_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.results_dir / "model_metrics_overall.csv", overall_rows)
    write_csv(args.results_dir / "model_metrics_by_horizon.csv", horizon_rows)
    write_csv(args.results_dir / "model_metrics_by_station.csv", station_rows_out)
    write_csv(args.results_dir / "model_metrics_station_macro.csv", macro_rows)
    write_csv(args.results_dir / "ablation_comparison_overall.csv", overall_rows)
    write_csv(args.results_dir / "ablation_comparison_by_horizon.csv", horizon_rows)
    write_csv(args.results_dir / "ablation_comparison_by_station.csv", station_rows_out)
    if "test" in plotted and no_graph_model is not None:
        plot_test_results(*plotted["test"], station_ids, args.results_dir)

    selected_val_loss = checkpoint.get("val_loss", checkpoint.get("val_huber", float("nan")))
    print(f"device={device} checkpoint_epoch={checkpoint['epoch']} val_loss_z={selected_val_loss:.6f}")
    print("Pooled metrics: all valid station/sample/horizon cells combined with the mask")
    print("split,model,pooled_MAE,pooled_RMSE,pooled_R2,count")
    for row in overall_rows:
        print(
            f"{row['split']},{row['model']},{float(row['mae']):.3f},"
            f"{float(row['rmse']):.3f},{float(row['r2']):.4f},{row['count']}"
        )
    print("Station-macro metrics: arithmetic mean of the five per-station masked metrics")
    print("split,model,macro_MAE,macro_RMSE,macro_R2,stations")
    for row in macro_rows:
        print(f"{row['split']},{row['model']},{float(row['mae']):.3f},{float(row['rmse']):.3f},{float(row['r2']):.4f},{row['station_count']}")
    print("Per-station masked MAE/RMSE for full ST-GNN and no_graph:")
    print("split,model,station_id,MAE,RMSE")
    for row in station_rows_out:
        print(f"{row['split']},{row['model']},{row['station_id']},{float(row['mae']):.3f},{float(row['rmse']):.3f}")
    if no_graph_model is not None and "test" in plotted:
        print("plots: results/ablation_mae_by_horizon.png, results/ablation_mae_by_station.png")
    print(f"metrics: {args.results_dir / 'model_metrics_*.csv'}")
    print(f"plots: {args.results_dir / 'model_predictions_validation.png'}, {args.results_dir / 'model_error_by_horizon.png'}")


if __name__ == "__main__":
    main()