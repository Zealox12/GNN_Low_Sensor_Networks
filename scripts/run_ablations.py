import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CHECKPOINT_DIR, DATA_DIR, RESULTS_DIR, SEED
from scripts.evaluate_baselines import load_split, masked_metrics
from src.engine.handoff_dataset import HandoffDataset
from src.engine.training import fit, seed_everything
from src.models.wind_gated_stgnn import WindGatedSTGNN


VARIANTS = {
    "full_huber": {"use_graph": True, "use_attention": True, "use_future_meteo": True, "loss": "huber"},
    "no_graph": {"use_graph": False, "use_attention": True, "use_future_meteo": True, "loss": "huber"},
    "no_attention": {"use_graph": True, "use_attention": False, "use_future_meteo": True, "loss": "huber"},
    "no_future_meteo": {"use_graph": True, "use_attention": True, "use_future_meteo": False, "loss": "huber"},
    "full_mse": {"use_graph": True, "use_attention": True, "use_future_meteo": True, "loss": "mse"},
}


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_checkpoint(
    checkpoint_path: Path,
    variant: str,
    split: str,
    batch_size: int,
    device: torch.device,
    mean: float,
    std: float,
) -> dict[str, object]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = WindGatedSTGNN(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    dataset = HandoffDataset(DATA_DIR, split)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    predictions: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for x, adjacency, future_meteo, _, _ in loader:
            pred = model(x.to(device), adjacency.to(device), future_meteo.to(device))
            predictions.append(pred.cpu().numpy())
    prediction = np.concatenate(predictions, axis=0) * std + mean
    _, target, mask = load_split(DATA_DIR, split)
    return {"split": split, "variant": variant, **masked_metrics(prediction, target, mask)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train controlled ST-GNN ablations on CUDA or CPU.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--include-full", action="store_true", help="retrain the full Huber model as the comparison")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )

    metadata = json.loads((DATA_DIR / "meta" / "handoff_info.json").read_text(encoding="utf-8"))
    pm25_stats = metadata["zscore_stats_train_only"]["pm25"]
    mean, std = float(pm25_stats["mean"]), float(pm25_stats["std"])
    train_dataset = HandoffDataset(DATA_DIR, "train")
    val_dataset = HandoffDataset(DATA_DIR, "val")
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    names = list(VARIANTS) if args.include_full else [name for name in VARIANTS if name != "full_huber"]
    rows: list[dict[str, object]] = []
    for name in names:
        variant = VARIANTS[name]
        seed_everything(args.seed)
        model = WindGatedSTGNN(
            use_graph=variant["use_graph"],
            use_attention=variant["use_attention"],
            use_future_meteo=variant["use_future_meteo"],
        )
        checkpoint_path = CHECKPOINT_DIR / f"ablation_{name}.pt"
        print(f"training={name} loss={variant['loss']} device={device}")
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
            loss_name=str(variant["loss"]),
        )
        best_epoch = min(history, key=lambda item: item["val_loss"])["epoch"]
        print(f"{name}: selected_epoch={best_epoch} val_loss={min(row['val_loss'] for row in history):.6f}")
        for split in ("val", "test"):
            row = evaluate_checkpoint(checkpoint_path, name, split, args.batch_size, device, mean, std)
            rows.append(row)
            print(
                f"  {split}: MAE={float(row['mae']):.3f} RMSE={float(row['rmse']):.3f} "
                f"R2={float(row['r2']):.4f} count={row['count']}"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / "ablation_metrics.csv"
    write_rows(output_path, rows)
    print(f"saved={output_path}")


if __name__ == "__main__":
    main()