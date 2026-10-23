import argparse
import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SEED
from scripts.evaluate_baselines import make_predictions, masked_metrics
from src.engine.handoff_dataset import HandoffDataset
from src.engine.training import fit, seed_everything
from src.models.wind_gated_stgnn import WindGatedSTGNN


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main() -> None:
    parser = argparse.ArgumentParser(description="Expanding-window monthly validation using strict train-only scaling.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/handoff_t0_strict"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/strict_scaler/walk_forward"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/checkpoints_strict/walk_forward"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )

    train_dataset = HandoffDataset(args.data_dir, "train")
    val_dataset = HandoffDataset(args.data_dir, "val")
    train_rows = read_rows(args.data_dir / "meta" / "train_sample_times.csv")
    val_rows = read_rows(args.data_dir / "meta" / "val_sample_times.csv")
    val_months = np.array([row["target_start"][:7] for row in val_rows])
    months = list(dict.fromkeys(val_months.tolist()))
    metadata = json.loads((args.data_dir / "meta" / "handoff_info.json").read_text(encoding="utf-8"))
    pm25_stats = metadata["zscore_stats_train_only"]["pm25"]
    mean, std = float(pm25_stats["mean"]), float(pm25_stats["std"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_rows: list[dict[str, object]] = []
    prior_val_indices: list[int] = []
    for fold_index, month in enumerate(months, start=1):
        current_indices = np.flatnonzero(val_months == month).tolist()
        validation_history_start = datetime.fromisoformat(val_rows[current_indices[0]]["history_start"])
        eligible_prior_indices = [
            index
            for index in prior_val_indices
            if datetime.fromisoformat(val_rows[index]["history_start"])
            + timedelta(hours=47)
            < validation_history_start
        ]
        components = [train_dataset]
        if eligible_prior_indices:
            components.append(Subset(val_dataset, eligible_prior_indices))
        base_train_end = datetime.fromisoformat(train_rows[-1]["history_start"]) + timedelta(hours=47)
        assert base_train_end < validation_history_start, (
            f"base train windows overlap {month} validation: {base_train_end} >= {validation_history_start}"
        )
        if eligible_prior_indices:
            prior_train_end = max(
                datetime.fromisoformat(val_rows[index]["history_start"]) + timedelta(hours=47)
                for index in eligible_prior_indices
            )
            assert prior_train_end < validation_history_start
        expanding_train = ConcatDataset(components)
        fold_val = Subset(val_dataset, current_indices)
        train_loader = DataLoader(expanding_train, batch_size=args.batch_size, shuffle=False, num_workers=0)
        val_loader = DataLoader(fold_val, batch_size=args.batch_size, shuffle=False, num_workers=0)

        seed_everything(SEED)
        model = WindGatedSTGNN()
        checkpoint_path = args.checkpoint_dir / f"walk_forward_{month}.pt"
        print(
            f"fold={fold_index}/{len(months)} month={month} "
            f"train_samples={len(expanding_train)} val_samples={len(fold_val)} "
            f"purged_prior_samples={len(prior_val_indices) - len(eligible_prior_indices)} device={device}"
        )
        history = fit(
            model,
            train_loader,
            val_loader,
            device,
            epochs=args.epochs,
            patience=args.patience,
            learning_rate=args.learning_rate,
            checkpoint_path=checkpoint_path,
            seed=SEED,
        )
        best = min(history, key=lambda row: row["val_loss"])
        saved = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(saved["model_state_dict"])
        model.to(device).eval()

        predictions: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        x_values: list[np.ndarray] = []
        for x, adjacency, meteo, target, mask in val_loader:
            with torch.no_grad():
                pred = model(x.to(device), adjacency.to(device), meteo.to(device))
            predictions.append(pred.cpu().numpy())
            targets.append(target.numpy())
            masks.append(mask.numpy())
            x_values.append(x.numpy())
        prediction_z = np.concatenate(predictions, axis=0)
        target_z = np.concatenate(targets, axis=0)
        mask = np.concatenate(masks, axis=0)
        x = np.concatenate(x_values, axis=0)
        prediction_raw = prediction_z * std + mean
        target_raw = target_z * std + mean
        baselines = make_predictions(
            x,
            scaler_mean=mean,
            pm25_std=std,
            train_target_mean=float(
                np.load(args.data_dir / "train" / "Y_target_raw.npy", mmap_mode="r")
                [np.load(args.data_dir / "train" / "Y_mask.npy", mmap_mode="r") > 0].mean()
            ),
        )
        for model_name, current_prediction in [("wind_gated_stgnn", prediction_raw), *baselines.items()]:
            metrics = masked_metrics(current_prediction, target_raw, mask)
            result_rows.append(
                {
                    "fold": fold_index,
                    "month": month,
                    "train_samples": len(expanding_train),
                    "validation_samples": len(fold_val),
                    "selected_epoch": best["epoch"],
                    "selected_val_huber_z": best["val_loss"],
                    "model": model_name,
                    **metrics,
                }
            )
            if model_name == "wind_gated_stgnn":
                print(
                    f"  model MAE={metrics['mae']:.3f} RMSE={metrics['rmse']:.3f} "
                    f"R2={metrics['r2']:.4f} val_huber_z={best['val_loss']:.5f}"
                )
        prior_val_indices.extend(current_indices)

    output_path = args.output_dir / "walk_forward_monthly_metrics.csv"
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)

    model_rows = [row for row in result_rows if row["model"] == "wind_gated_stgnn"]
    baseline_rows = [row for row in result_rows if row["model"] == "same_hour_yesterday"]
    fig, axis = plt.subplots(figsize=(10, 5))
    axis.plot([row["month"] for row in model_rows], [row["mae"] for row in model_rows], marker="o", label="ST-GNN")
    axis.plot([row["month"] for row in baseline_rows], [row["mae"] for row in baseline_rows], marker="o", label="Yesterday")
    axis.set_xlabel("Validation target month")
    axis.set_ylabel("Masked MAE (ug/m3)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "walk_forward_monthly_mae.png", dpi=150)
    plt.close(fig)

    print("month,model,MAE,RMSE,R2")
    for row in result_rows:
        print(f"{row['month']},{row['model']},{float(row['mae']):.3f},{float(row['rmse']):.3f},{float(row['r2']):.4f}")
    print(f"saved={output_path}")
    print(f"plot={args.output_dir / 'walk_forward_monthly_mae.png'}")


if __name__ == "__main__":
    main()
