import argparse
import csv
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    CHECKPOINT_DIR,
    VARIANT_DATA_DIRS,
    DROPOUT,
    F,
    GAT_HEADS,
    GAT_HIDDEN,
    GAT_OUT,
    GRU_HIDDEN,
    LSTM_HIDDEN,
    N,
    RESULTS_DIR,
    SEED,
    T_OUT,
    USE_WEATHER_LSTM,
    WEATHER_LOSS_WEIGHT,
)
from src.engine.handoff_dataset import HandoffDataset
from src.engine.training import fit, run_epoch, seed_everything
from src.models.wind_gated_stgnn import WindGatedSTGNN, count_parameters


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Karachi wind-aware ST-GNN.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overfit-samples", type=int, default=0)
    parser.add_argument("--no-graph", action="store_true", help="bypass SpatialGAT and feed X_history directly to the temporal model")
    parser.add_argument("--checkpoint", default="wind_gated_stgnn.pt")
    parser.add_argument("--variant", choices=tuple(VARIANT_DATA_DIRS), default="A")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument(
        "--use-weather-lstm",
        action="store_true",
        default=USE_WEATHER_LSTM,
        help="predict future weather from historical weather instead of using ERA5 actuals",
    )
    parser.add_argument("--weather-loss-weight", type=float, default=WEATHER_LOSS_WEIGHT)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.data_dir is None:
        args.data_dir = VARIANT_DATA_DIRS[args.variant]
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested, but the selected PyTorch build has no CUDA support")

    seed_everything(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    train_dataset = HandoffDataset(args.data_dir, "train")
    val_dataset = HandoffDataset(args.data_dir, "validation")
    overfit = args.overfit_samples > 0
    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)
    if overfit:
        subset_count = min(args.overfit_samples, len(train_dataset))
        train_dataset = Subset(train_dataset, range(subset_count))
        val_dataset = train_dataset
        print(f"overfit check: chronological first {subset_count} train samples")

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, generator=train_generator,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    model = WindGatedSTGNN(
        in_features=F,
        gat_hidden=GAT_HIDDEN,
        gat_out=GAT_OUT,
        gat_heads=GAT_HEADS,
        lstm_hidden=LSTM_HIDDEN,
        gru_hidden=GRU_HIDDEN,
        prediction_horizon=T_OUT,
        dropout=0.0 if overfit else DROPOUT,
        use_graph=not args.no_graph,
        use_weather_lstm=args.use_weather_lstm,
        weather_loss_weight=args.weather_loss_weight,
    )
    model.weather_loss_weight = args.weather_loss_weight
    checkpoint_path = args.checkpoint_dir / ("overfit_64.pt" if overfit else args.checkpoint)
    history = fit(
        model,
        train_loader,
        val_loader,
        device,
        epochs=args.epochs,
        patience=args.patience,
        learning_rate=args.learning_rate,
        checkpoint_path=checkpoint_path,
        seed=args.seed,
        weather_loss_weight=args.weather_loss_weight,
    )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.results_dir / ("overfit_history.csv" if overfit else "training_history.csv")
    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    best_row = min(history, key=lambda row: row["val_loss"])
    print(f"device={device} parameters={count_parameters(model)}")
    print(f"use_graph={model.use_graph}")
    print(f"use_weather_lstm={model.use_weather_lstm}")
    print(
        "weather_mode="
        + (
            "predicted future weather (weather LSTM)"
            if model.use_weather_lstm
            else "oracle future weather (ERA5 actuals)"
        )
    )
    print(f"best_epoch={best_row['epoch']} best_huber={best_row['val_loss']:.6f}")
    print(f"checkpoint={checkpoint_path}")
    print(f"history={history_path}")


if __name__ == "__main__":
    main()
