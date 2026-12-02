from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine.metrics_extra import apply_eval_masks, masked_validation_metrics


T_IN = 8
T_OUT = 8
ALPHAS = (0.1, 1.0, 10.0, 100.0)
DATASETS = ("knowair_cone90", "knowair_cone45")


def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"{timestamp} {message}", flush=True)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _split_dir(dataset_dir: Path, split: str) -> Path:
    candidate = dataset_dir / split
    if split == "val" and not candidate.is_dir():
        candidate = dataset_dir / "validation"
    return candidate


def _feature_matrix(
    x_features: np.ndarray,
    f_meteo: np.ndarray,
    starts: np.ndarray,
    station: int,
    horizon: int,
) -> np.ndarray:
    history_indices = starts[:, None] + np.arange(T_IN, dtype=np.int64)[None, :]
    target_indices = starts + T_IN + horizon
    history_pm25 = np.asarray(
        x_features[history_indices, station, 0],
        dtype=np.float32,
    )
    history_meteo = np.asarray(
        x_features[history_indices, station, 1:18],
        dtype=np.float32,
    ).reshape(starts.size, T_IN * 17)
    target_meteo = np.asarray(
        f_meteo[target_indices, station, :],
        dtype=np.float32,
    )
    return np.concatenate(
        (
            history_pm25,
            history_meteo,
            target_meteo,
        ),
        axis=1,
    )


def _load_split(
    dataset_dir: Path,
    split: str,
) -> tuple[np.ndarray, ...]:
    split_dir = _split_dir(dataset_dir, split)
    starts = np.load(
        split_dir / "sample_start_indices.npy",
        mmap_mode="r",
    )
    x_features = np.load(
        split_dir / "X_features.npy",
        mmap_mode="r",
    )
    f_meteo = np.load(
        split_dir / "F_meteo.npy",
        mmap_mode="r",
    )
    pm25_raw = np.load(
        split_dir / "PM25_raw.npy",
        mmap_mode="r",
    )
    y_mask = np.load(
        split_dir / "Y_mask.npy",
        mmap_mode="r",
    )
    if x_features.ndim != 3 or x_features.shape[2] != 18:
        raise ValueError(
            f"{split} X_features must have shape (T,N,18), got {x_features.shape}"
        )
    time_count, node_count, _ = x_features.shape
    if f_meteo.shape != (time_count, node_count, 17):
        raise ValueError(
            f"{split} F_meteo must have shape (T,N,17), got {f_meteo.shape}"
        )
    if pm25_raw.shape != (time_count, node_count) or y_mask.shape != (
        time_count,
        node_count,
    ):
        raise ValueError(
            f"{split} PM25_raw and Y_mask must have shape (T,N)"
        )
    if starts.ndim != 1 or not np.issubdtype(starts.dtype, np.integer):
        raise ValueError(f"{split} sample_start_indices must be a 1-D integer array")
    if starts.size > 1 and np.any(np.diff(starts) <= 0):
        raise ValueError(f"{split} sample_start_indices must be chronological")
    if starts.size:
        final_start = time_count - T_IN - T_OUT
        if int(starts.min()) < 0 or int(starts.max()) > final_start:
            raise ValueError(f"{split} contains a start outside its split")
    return starts, x_features, f_meteo, pm25_raw, y_mask


def _fit_models(
    train_starts: np.ndarray,
    train_x: np.ndarray,
    train_meteo: np.ndarray,
    train_mask: np.ndarray,
) -> tuple[dict[tuple[int, int], Ridge], dict[str, dict[str, float]]]:
    node_count = int(train_x.shape[1])
    window_count = int(train_starts.size)
    holdout_start = int(math.floor(window_count * 0.85))
    if holdout_start < 1 or holdout_start >= window_count:
        raise ValueError(
            "Training split needs at least two windows for chronological "
            "15% alpha holdout"
        )

    models: dict[tuple[int, int], Ridge] = {}
    chosen_alphas: dict[str, dict[str, float]] = {}
    progress_thresholds = {
        max(1, math.ceil(node_count * percent / 10.0))
        for percent in range(10, 101, 10)
    }
    started_at = time.perf_counter()
    for station in range(node_count):
        station_alphas: dict[str, float] = {}
        for horizon in range(T_OUT):
            features = _feature_matrix(
                train_x,
                train_meteo,
                train_starts,
                station,
                horizon,
            )
            target_indices = train_starts + T_IN + horizon
            targets = np.asarray(
                train_x[target_indices, station, 0],
                dtype=np.float64,
            )
            observed = (
                np.asarray(train_mask[target_indices, station]) > 0
            ) & np.isfinite(targets)
            fit_observed = observed[:holdout_start]
            holdout_observed = observed[holdout_start:]
            if not np.any(fit_observed):
                raise ValueError(
                    f"no observed training targets for station {station}, "
                    f"horizon {horizon}"
                )
            if not np.any(holdout_observed):
                raise ValueError(
                    f"no observed chronological holdout targets for station "
                    f"{station}, horizon {horizon}"
                )

            best_alpha: float | None = None
            best_mse = float("inf")
            for alpha in ALPHAS:
                candidate = Ridge(alpha=alpha)
                candidate.fit(
                    features[:holdout_start][fit_observed],
                    targets[:holdout_start][fit_observed],
                )
                holdout_prediction = candidate.predict(
                    features[holdout_start:][holdout_observed]
                )
                mse = float(
                    np.mean(
                        np.square(
                            holdout_prediction
                            - targets[holdout_start:][holdout_observed]
                        )
                    )
                )
                if mse < best_mse:
                    best_alpha = alpha
                    best_mse = mse

            if best_alpha is None:
                raise RuntimeError(
                    f"alpha selection failed for station {station}, horizon {horizon}"
                )
            final_model = Ridge(alpha=best_alpha)
            final_model.fit(features[observed], targets[observed])
            models[(station, horizon)] = final_model
            station_alphas[f"h{horizon + 1}"] = best_alpha

        chosen_alphas[str(station)] = station_alphas
        completed_stations = station + 1
        if completed_stations in progress_thresholds:
            elapsed = time.perf_counter() - started_at
            _log(
                f"ridge fit stations={completed_stations}/{node_count} "
                f"elapsed={elapsed:.1f}s"
            )
    return models, chosen_alphas


def _run_dataset(dataset: str, output_dir: Path) -> None:
    dataset_dir = PROJECT_ROOT / "data_e" / "built" / dataset
    metadata = _read_json(dataset_dir / "metadata.json")
    scaler = _read_json(dataset_dir / "scaler_stats.json")
    if metadata.get("target_transform") != "zscore":
        raise ValueError(
            f"{dataset} target transform must be zscore, "
            f"got {metadata.get('target_transform')!r}"
        )
    mean = float(scaler["mean"])
    std = float(scaler["std"])
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
        raise ValueError(f"Invalid target scaler mean/std: {mean}, {std}")
    if int(metadata["T_in"]) != T_IN or int(metadata["T_out"]) != T_OUT:
        raise ValueError("KnowAir metadata window dimensions differ from Ridge settings")

    train_starts, train_x, train_meteo, _, train_mask = _load_split(
        dataset_dir,
        "train",
    )
    val_starts, val_x, val_meteo, val_pm25_raw, val_y_mask = _load_split(
        dataset_dir,
        "val",
    )
    node_count = int(train_x.shape[1])
    if node_count != int(metadata["N"]) or val_x.shape[1] != node_count:
        raise ValueError("Feature node count does not match metadata or splits")
    _log(
        f"dataset={dataset} train_windows={len(train_starts)} "
        f"val_windows={len(val_starts)} nodes={node_count}"
    )

    fit_started = time.perf_counter()
    models, chosen_alphas = _fit_models(
        train_starts,
        train_x,
        train_meteo,
        train_mask,
    )
    fit_seconds = time.perf_counter() - fit_started

    inference_started = time.perf_counter()
    target_indices = val_starts[:, None] + T_IN + np.arange(T_OUT)[None, :]
    target_z = np.asarray(
        val_x[target_indices, :, 0],
        dtype=np.float64,
    )
    target_raw = np.asarray(
        val_pm25_raw[target_indices],
        dtype=np.float64,
    )
    observed_mask = np.asarray(val_y_mask[target_indices]) > 0
    observed_for_check = observed_mask & np.isfinite(target_raw)
    if not np.any(observed_for_check):
        raise ValueError("validation split has no observed target cells")
    inverse_target = target_z * std + mean
    max_inverse_difference = float(
        np.max(
            np.abs(
                inverse_target[observed_for_check]
                - target_raw[observed_for_check]
            )
        )
    )
    if not np.allclose(
        inverse_target[observed_for_check],
        target_raw[observed_for_check],
        rtol=1e-5,
        atol=1e-4,
    ):
        raise ValueError(
            f"{dataset} validation inverse-transform check failed; "
            f"max abs diff={max_inverse_difference:.9g}"
        )

    eval_node_mask = np.load(
        dataset_dir / "eval_node_mask.npy",
        mmap_mode="r",
    )
    if eval_node_mask.shape != (node_count,):
        raise ValueError(
            f"eval_node_mask must have shape ({node_count},), "
            f"got {eval_node_mask.shape}"
        )
    valid = apply_eval_masks(
        observed_mask,
        np.asarray(eval_node_mask, dtype=bool),
    )
    prediction_z = np.empty_like(target_z, dtype=np.float32)
    for station in range(node_count):
        for horizon in range(T_OUT):
            features = _feature_matrix(
                val_x,
                val_meteo,
                val_starts,
                station,
                horizon,
            )
            prediction_z[:, horizon, station] = models[
                (station, horizon)
            ].predict(features).astype(np.float32)

    predictions_raw = (
        prediction_z.astype(np.float64) * std + mean
    ).astype(np.float32)
    inference_seconds = time.perf_counter() - inference_started

    output_dir.mkdir(parents=True, exist_ok=False)
    np.save(output_dir / "validation_predictions.npy", predictions_raw)
    metrics = masked_validation_metrics(
        target_raw,
        predictions_raw,
        valid,
        step_hours=int(metadata["step_hours"]),
    )
    expected_val_cells = int(metadata["expected_val_cells"])
    actual_val_cells = int(metrics["valid_cells"])
    if actual_val_cells != expected_val_cells:
        raise ValueError(
            f"{dataset} valid_cells={actual_val_cells}, "
            f"expected {expected_val_cells}"
        )
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True, allow_nan=True)
        handle.write("\n")
    (output_dir / "chosen_alphas.json").write_text(
        json.dumps(
            {
                "alpha_grid": list(ALPHAS),
                "by_station": chosen_alphas,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "run_time.json").write_text(
        json.dumps(
            {
                "fit_seconds": fit_seconds,
                "inference_seconds": inference_seconds,
                "n_models": len(models),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    per_horizon = ", ".join(
        f"{name}={float(value):.4f}"
        for name, value in metrics["per_horizon_mae"].items()
    )
    _log(
        f"summary dataset={dataset} MAE={float(metrics['masked_mae']):.4f} "
        f"RMSE={float(metrics['masked_rmse']):.4f} "
        f"R2={float(metrics['overall_r2']):.4f} "
        f"valid_cells={actual_val_cells} per_horizon_MAE[{per_horizon}]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the station/horizon Ridge baseline on KnowAir validation data."
    )
    parser.add_argument(
        "--dataset",
        choices=(*DATASETS, "both"),
        default="knowair_cone90",
    )
    args = parser.parse_args()
    datasets = DATASETS if args.dataset == "both" else (args.dataset,)
    results_root = PROJECT_ROOT / "results_data_e"
    output_dirs = [
        results_root / dataset / "ridge_ar" / "bundled"
        for dataset in datasets
    ]
    existing = [path for path in output_dirs if path.exists()]
    if existing:
        paths = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Refusing to overwrite existing Ridge output folder(s): {paths}"
        )

    for dataset, output_dir in zip(datasets, output_dirs):
        _run_dataset(dataset, output_dir)


if __name__ == "__main__":
    main()
