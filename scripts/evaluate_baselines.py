import argparse
import csv
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_DIR, RESULTS_DIR
from src.engine.handoff_dataset import require_development_split
from src.engine.target_transforms import inverse_transform, load_target_transform

DEFAULT_DATA_DIR = DATA_DIR
DEFAULT_OUTPUT_DIR = RESULTS_DIR
BASELINE_NAMES = ("last_value", "same_hour_yesterday", "train_mean")


def masked_metrics(
    prediction: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> dict[str, float]:
    valid = (mask > 0) & np.isfinite(target)
    actual = target[valid]
    predicted = prediction[valid]
    if actual.size == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "count": 0}

    error = predicted - actual
    squared_error = np.square(error)
    total_sum_squares = np.square(actual - actual.mean()).sum()
    r2 = 1.0 - squared_error.sum() / total_sum_squares if total_sum_squares > 0 else float("nan")
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(squared_error.mean())),
        "r2": float(r2),
        "count": int(actual.size),
    }


def load_split(data_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split = require_development_split(split)
    split_dir = data_dir / split
    x = np.load(split_dir / "X_history.npy", mmap_mode="r")  # (S, 24, N, 7)
    target = np.load(split_dir / "Y_target_raw.npy", mmap_mode="r")  # (S, 24, N), ug/m3
    mask = np.load(split_dir / "Y_mask.npy", mmap_mode="r")  # (S, 24, N)
    assert x.ndim == 4 and x.shape[1] == 24 and x.shape[-1] == 7, x.shape
    assert target.shape == mask.shape == (x.shape[0], 24, x.shape[2])
    assert np.array_equal(mask == 0, np.isnan(target)), split
    return x, target, mask


def make_predictions(
    x: np.ndarray,
    scaler_mean: float,
    pm25_std: float,
    train_target_mean: float,
    variant: str = "A",
) -> dict[str, np.ndarray]:
    history_raw = inverse_transform(x[..., 0], variant, scaler_mean, pm25_std)
    last_value = np.repeat(history_raw[:, -1:, :], repeats=24, axis=1)
    yesterday = history_raw[:, :24, :]
    train_mean = np.full(yesterday.shape, train_target_mean, dtype=np.float32)
    result = {
        "last_value": last_value,
        "same_hour_yesterday": yesterday,
        "train_mean": train_mean,
    }
    for name, prediction in result.items():
        assert prediction.shape == (x.shape[0], 24, x.shape[2]), (name, prediction.shape)
        assert np.isfinite(prediction).all(), name
    return result


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_split(
    data_dir: Path,
    split: str,
    variant: str,
    scaler_mean: float,
    pm25_std: float,
    train_target_mean: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, np.ndarray]]:
    x, target, mask = load_split(data_dir, split)
    predictions = make_predictions(
        x, scaler_mean, pm25_std, train_target_mean, variant=variant
    )
    overall_rows: list[dict[str, object]] = []
    horizon_rows: list[dict[str, object]] = []

    for baseline_name in BASELINE_NAMES:
        prediction = predictions[baseline_name]
        metrics = masked_metrics(prediction, target, mask)
        overall_rows.append(
            {
                "split": split,
                "baseline": baseline_name,
                "weather_mode": "baseline (weather unused)",
                **metrics,
            }
        )
        for step in range(24):
            step_metrics = masked_metrics(prediction[:, step], target[:, step], mask[:, step])
            horizon_rows.append(
                {
                    "split": split,
                    "baseline": baseline_name,
                    "weather_mode": "baseline (weather unused)",
                    "horizon_hour": step + 1,
                    **step_metrics,
                }
            )
    return overall_rows, horizon_rows, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PM2.5 persistence baselines.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    variant, scaler_mean, pm25_std = load_target_transform(args.data_dir)
    train_y = np.load(args.data_dir / "train" / "Y_target_raw.npy", mmap_mode="r")
    train_mask = np.load(args.data_dir / "train" / "Y_mask.npy", mmap_mode="r")
    train_valid = (train_mask > 0) & np.isfinite(train_y)
    train_target_mean = float(np.asarray(train_y[train_valid]).mean())

    overall_rows: list[dict[str, object]] = []
    horizon_rows: list[dict[str, object]] = []
    horizon_summary: list[str] = []
    print(f"train-only observed target mean: {train_target_mean:.3f} ug/m3")
    for split in ("validation",):
        split_overall, split_horizons, predictions = evaluate_split(
            args.data_dir, split, variant, scaler_mean, pm25_std, train_target_mean
        )
        overall_rows.extend(split_overall)
        horizon_rows.extend(split_horizons)

        # Show representative horizons on screen; the CSV contains all 24 steps.
        x, _, _ = load_split(args.data_dir, split)
        _, target, mask = load_split(args.data_dir, split)
        horizon_summary.append(f"{split}: X={x.shape}, Y={target.shape}, M={mask.shape}")
        for baseline_name in BASELINE_NAMES:
            by_step = [
                row for row in split_horizons if row["baseline"] == baseline_name
            ]
            selected = [by_step[index] for index in (0, 5, 11, 23)]
            horizon_summary.append(
                f"  {baseline_name} MAE h1/h6/h12/h24="
                + "/".join(f"{float(row['mae']):.3f}" for row in selected)
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    overall_path = args.output_dir / "baselines_overall.csv"
    horizon_path = args.output_dir / "baselines_by_horizon.csv"
    write_csv(overall_path, overall_rows)
    write_csv(horizon_path, horizon_rows)

    print("Masked metrics in raw PM2.5 (ug/m3):")
    print("split,baseline,MAE,RMSE,R2,count")
    for row in overall_rows:
        print(
            f"{row['split']},{row['baseline']},{float(row['mae']):.3f},"
            f"{float(row['rmse']):.3f},{float(row['r2']):.4f},{row['count']}"
        )
    print("Horizon metrics (MAE shown for h1/h6/h12/h24; full 1-24 tables saved):")
    print("\n".join(horizon_summary))
    print(f"saved: {overall_path}")
    print(f"saved: {horizon_path}")


if __name__ == "__main__":
    main()