import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch.utils.data import DataLoader

from config import (
    RESULTS_DIR,
    VARIANT_CHANNELS,
    VARIANT_DATA_DIRS,
    VARIANT_STATION_COUNTS,
)
from src.engine.continuous_dataset import (
    HISTORY_HOURS,
    HORIZON_HOURS,
    ContinuousWindowDataset,
)
from src.engine.metrics_extra import masked_validation_metrics
from src.engine.phase3_pipeline import (
    WEATHER_LABEL,
    WEATHER_LSTM_LABEL,
    _station_ids,
    _write_validation_predictions,
)
from src.models.wind_gated_stgnn import WindGatedSTGNN


EXPECTED_VALID_CELLS = 161835
SEEDS = (42, 43, 44)
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)
WEATHER_BATCH_SIZE = 64

WindowData = dict[str, np.ndarray]


def _target_statistics(data_dir: Path) -> tuple[float, float]:
    metadata_path = data_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    transform = metadata.get("pm25_transform")
    if not isinstance(transform, dict):
        pm25 = metadata.get("pm25")
        transform = pm25.get("transform") if isinstance(pm25, dict) else None
    if not isinstance(transform, dict):
        raise ValueError(
            f"Missing PM2.5 transform statistics in {metadata_path}"
        )
    mean = float(transform["mean"])
    std = float(transform["std"])
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError(
            f"Invalid PM2.5 transform statistics in {metadata_path}: "
            f"mean={mean}, std={std}"
        )
    return mean, std


def _prepare_windows(
    dataset: ContinuousWindowDataset,
    mean: float,
    std: float,
) -> WindowData:
    if len(dataset) == 0:
        raise ValueError(f"{dataset.split} split contains no forecast windows")

    starts = dataset.starts
    history_indices = starts[:, None] + np.arange(HISTORY_HOURS)[None, :]
    target_indices = (
        starts[:, None]
        + HISTORY_HOURS
        + np.arange(HORIZON_HOURS)[None, :]
    )
    history_features = dataset.x_features[history_indices]
    history_missing_values = history_features[..., 6]
    if not np.isin(history_missing_values, (0.0, 1.0)).all():
        raise ValueError("X_features channel 6 must be a binary missing mask")
    history_missing = history_missing_values == 1.0
    history_observed = ~history_missing
    history_raw = np.asarray(
        dataset.target_raw[history_indices], dtype=np.float64
    )
    if np.any(history_observed & ~np.isfinite(history_raw)):
        raise ValueError(
            "X_features channel 6 marks a missing PM2.5 history value as observed"
        )
    if np.any(history_observed & (history_raw < 0)):
        raise ValueError("Observed raw PM2.5 history values must be non-negative")

    history_pm_z = np.zeros(history_raw.shape, dtype=np.float64)
    history_pm_z[history_observed] = (
        np.log1p(history_raw[history_observed]) - mean
    ) / std
    history_weather = np.asarray(history_features[..., 1:6], dtype=np.float64)
    future_weather = np.asarray(
        dataset.x_features[target_indices][..., 1:3], dtype=np.float64
    )
    if not np.isfinite(history_weather).all():
        raise ValueError("History weather features contain non-finite values")
    if not np.isfinite(future_weather).all():
        raise ValueError("Target-hour weather features contain non-finite values")

    target_raw = np.asarray(
        dataset.target_raw[target_indices], dtype=np.float64
    )
    target_valid = dataset.mask[target_indices] == 1.0
    if np.any(target_valid & ~np.isfinite(target_raw)):
        raise ValueError("M_mask marks a non-finite PM2.5 target as valid")
    if np.any(target_valid & (target_raw < 0)):
        raise ValueError("Observed raw PM2.5 targets must be non-negative")
    target_z = np.zeros(target_raw.shape, dtype=np.float64)
    target_z[target_valid] = (
        np.log1p(target_raw[target_valid]) - mean
    ) / std

    return {
        "history_pm_z": history_pm_z,
        "history_missing": history_missing,
        "history_raw": history_raw,
        "history_weather": history_weather,
        "future_weather": future_weather,
        "target_raw": target_raw,
        "target_z": target_z,
        "target_valid": target_valid,
        "target_timestamps": dataset.timestamps[target_indices],
    }


def _training_station_means(dataset: ContinuousWindowDataset) -> np.ndarray:
    observed = dataset.mask == 1.0
    means = np.empty(dataset.station_count, dtype=np.float64)
    for station_index in range(dataset.station_count):
        values = dataset.target_raw[observed[:, station_index], station_index]
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError(
                f"Training data has no valid raw PM2.5 values for station "
                f"{station_index}"
            )
        means[station_index] = float(np.mean(values))
    return means


def _feature_matrix(
    windows: WindowData,
    station_index: int,
    horizon_index: int,
    future_weather: np.ndarray | None = None,
) -> np.ndarray:
    weather = (
        windows["future_weather"]
        if future_weather is None
        else future_weather
    )
    history_weather = windows["history_weather"][:, :, station_index, :]
    matrix = np.concatenate(
        (
            windows["history_pm_z"][:, :, station_index],
            windows["history_missing"][:, :, station_index].astype(np.float64),
            history_weather.reshape(history_weather.shape[0], -1),
            weather[:, horizon_index, station_index, :],
        ),
        axis=1,
    )
    if not np.isfinite(matrix).all():
        raise ValueError("Ridge feature matrix contains non-finite values")
    return matrix


def _fit_ridge_models(
    train_windows: WindowData,
    station_ids: list[str],
) -> tuple[dict[tuple[int, int], Ridge], dict[str, dict[str, float]]]:
    window_count = train_windows["target_valid"].shape[0]
    chronological_cutoff = int(np.floor(window_count * 0.85))
    if chronological_cutoff <= 0 or chronological_cutoff >= window_count:
        raise ValueError(
            "Training split is too small for a chronological 15% alpha holdout"
        )

    window_indices = np.arange(window_count)
    models: dict[tuple[int, int], Ridge] = {}
    chosen_alphas: dict[str, dict[str, float]] = {
        station_id: {} for station_id in station_ids
    }
    for station_index, station_id in enumerate(station_ids):
        for horizon_index in range(HORIZON_HOURS):
            features = _feature_matrix(
                train_windows, station_index, horizon_index
            )
            targets = train_windows["target_z"][:, horizon_index, station_index]
            observed = train_windows["target_valid"][:, horizon_index, station_index]
            fit_rows = observed & (window_indices < chronological_cutoff)
            holdout_rows = observed & (window_indices >= chronological_cutoff)
            if not fit_rows.any() or not holdout_rows.any():
                raise ValueError(
                    f"No observed target in training/holdout for station "
                    f"{station_id}, horizon {horizon_index + 1}"
                )

            best_alpha: float | None = None
            best_mse = float("inf")
            for alpha in RIDGE_ALPHAS:
                candidate = Ridge(alpha=alpha)
                candidate.fit(features[fit_rows], targets[fit_rows])
                residuals = candidate.predict(features[holdout_rows]) - targets[
                    holdout_rows
                ]
                mse = float(np.mean(np.square(residuals)))
                if not np.isfinite(mse):
                    raise ValueError(
                        f"Non-finite holdout MSE for station {station_id}, "
                        f"horizon {horizon_index + 1}, alpha={alpha}"
                    )
                if mse < best_mse:
                    best_alpha = alpha
                    best_mse = mse

            if best_alpha is None:
                raise RuntimeError(
                    f"Could not select Ridge alpha for station {station_id}, "
                    f"horizon {horizon_index + 1}"
                )
            final_model = Ridge(alpha=best_alpha)
            final_model.fit(features[observed], targets[observed])
            models[(station_index, horizon_index)] = final_model
            chosen_alphas[station_id][f"{horizon_index + 1}h"] = best_alpha

    return models, chosen_alphas


def _predict_ridge(
    models: dict[tuple[int, int], Ridge],
    windows: WindowData,
    mean: float,
    std: float,
    future_weather: np.ndarray | None = None,
) -> np.ndarray:
    target_shape = windows["target_raw"].shape
    prediction_z = np.empty(target_shape, dtype=np.float64)
    for station_index in range(target_shape[2]):
        for horizon_index in range(HORIZON_HOURS):
            features = _feature_matrix(
                windows, station_index, horizon_index, future_weather
            )
            prediction_z[:, horizon_index, station_index] = models[
                (station_index, horizon_index)
            ].predict(features)
    with np.errstate(over="raise", invalid="raise"):
        return np.expm1(prediction_z * std + mean)


def _persistence_predictions(
    windows: WindowData,
    station_means: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    target_valid = windows["target_valid"]
    history_raw = windows["history_raw"]
    history_observed = ~windows["history_missing"]
    target_shape = windows["target_raw"].shape
    station_mean_broadcast = station_means[None, None, :]

    last_observed = history_observed[:, -1, :]
    last_raw = history_raw[:, -1, :]
    t1_strict_mask = target_valid & last_observed[:, None, :]
    t1_strict_value = np.where(last_observed, last_raw, np.nan)
    t1_strict_prediction = np.broadcast_to(
        t1_strict_value[:, None, :], target_shape
    ).copy()
    t1_filled_value = np.where(last_observed, last_raw, station_means[None, :])
    t1_filled_prediction = np.broadcast_to(
        t1_filled_value[:, None, :], target_shape
    ).copy()

    # Forecast horizon h maps to history row h-1 for the 24-hour lag.
    t24_strict_mask = target_valid & history_observed
    t24_strict_prediction = np.where(history_observed, history_raw, np.nan)
    t24_filled_prediction = np.where(
        history_observed, history_raw, station_mean_broadcast
    )
    return {
        "t1_strict": (t1_strict_prediction, t1_strict_mask),
        "t1_filled": (t1_filled_prediction, target_valid),
        "t24_strict": (t24_strict_prediction, t24_strict_mask),
        "t24_filled": (t24_filled_prediction, target_valid),
    }


def _write_result(
    output_dir: Path,
    variant: str,
    prediction: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    timestamps: np.ndarray,
    station_ids: list[str],
    weather_mode: str,
    fit_seconds: float,
    inference_seconds: float,
    n_models: int,
    chosen_alphas: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = masked_validation_metrics(target, prediction, valid)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    empty_prediction = np.full(target.shape, np.nan, dtype=np.float64)
    empty_valid = np.zeros(valid.shape, dtype=bool)
    _write_validation_predictions(
        output_dir / "validation_predictions.csv",
        prediction,
        target,
        valid,
        timestamps,
        station_ids,
        empty_prediction,
        empty_valid,
        empty_prediction,
        empty_valid,
        variant,
        ablation="none",
        weather_mode=weather_mode,
    )
    (output_dir / "run_time.json").write_text(
        json.dumps(
            {
                "fit_seconds": float(fit_seconds),
                "inference_seconds": float(inference_seconds),
                "n_models": int(n_models),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    if chosen_alphas is not None:
        (output_dir / "chosen_alphas.json").write_text(
            json.dumps(chosen_alphas, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return metrics


def _predict_weather_lstm(
    checkpoint_path: Path,
    dataset: ContinuousWindowDataset,
) -> np.ndarray:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = WindGatedSTGNN.from_config(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    if model.weather_predictor is None:
        raise ValueError(
            f"Checkpoint does not contain a weather predictor: {checkpoint_path}"
        )

    predictions: list[np.ndarray] = []
    loader = DataLoader(
        dataset,
        batch_size=WEATHER_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    with torch.inference_mode():
        for batch in loader:
            history = batch["X_history"]
            predicted_weather = model.weather_predictor(history[..., 1:3])
            predictions.append(predicted_weather.cpu().numpy())
    return np.concatenate(predictions, axis=0)


def _mean_and_sample_sd(values: list[float]) -> tuple[float | None, float | None]:
    finite = np.asarray([value for value in values if np.isfinite(value)])
    if finite.size == 0:
        return None, None
    mean = float(finite.mean())
    sample_sd = float(finite.std(ddof=1)) if finite.size > 1 else None
    return mean, sample_sd


def _write_seed_summary(
    path: Path,
    seed_metrics: dict[int, dict[str, Any]],
    skipped_seeds: dict[str, str],
) -> None:
    summary: dict[str, Any] = {
        "seeds": sorted(seed_metrics),
        "skipped_seeds": skipped_seeds,
        "seed_count": len(seed_metrics),
        "mean": {},
        "sample_sd_ddof_1": {},
    }
    metric_keys = (
        list(next(iter(seed_metrics.values())).keys())
        if seed_metrics
        else ()
    )
    for metric_key in metric_keys:
        values = [metrics[metric_key] for metrics in seed_metrics.values()]
        if isinstance(values[0], dict):
            mean_values: dict[str, float | None] = {}
            sd_values: dict[str, float | None] = {}
            for horizon in values[0]:
                mean_values[horizon], sd_values[horizon] = _mean_and_sample_sd(
                    [float(value[horizon]) for value in values]
                )
            summary["mean"][metric_key] = mean_values
            summary["sample_sd_ddof_1"][metric_key] = sd_values
        else:
            mean_value, sd_value = _mean_and_sample_sd(
                [float(value) for value in values]
            )
            summary["mean"][metric_key] = mean_value
            summary["sample_sd_ddof_1"][metric_key] = sd_value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _run_variant(variant: str) -> None:
    data_dir = VARIANT_DATA_DIRS[variant]
    mean, std = _target_statistics(data_dir)
    channel_count = VARIANT_CHANNELS[variant]
    station_count = VARIANT_STATION_COUNTS[variant]
    train_dataset = ContinuousWindowDataset(
        data_dir,
        variant,
        "train",
        channel_count=channel_count,
        station_count=station_count,
    )
    validation_dataset = ContinuousWindowDataset(
        data_dir,
        variant,
        "validation",
        channel_count=channel_count,
        station_count=station_count,
    )
    train_windows = _prepare_windows(train_dataset, mean, std)
    validation_windows = _prepare_windows(validation_dataset, mean, std)
    validation_cells = int(validation_windows["target_valid"].sum())
    if validation_cells != EXPECTED_VALID_CELLS:
        raise ValueError(
            f"{variant} validation valid_cells={validation_cells}; "
            f"expected {EXPECTED_VALID_CELLS}"
        )
    station_ids = _station_ids(data_dir, station_count)
    station_means = _training_station_means(train_dataset)
    target = validation_windows["target_raw"]
    target_valid = validation_windows["target_valid"]
    timestamps = validation_windows["target_timestamps"]
    variant_root = RESULTS_DIR / "phase3" / variant

    inference_started = time.perf_counter()
    persistence_results = _persistence_predictions(
        validation_windows, station_means
    )
    persistence_inference_seconds = time.perf_counter() - inference_started
    for baseline_name, (prediction, valid) in persistence_results.items():
        baseline_path = (
            variant_root
            / ("persistence_t1" if baseline_name.startswith("t1") else "persistence_t24")
            / baseline_name.removeprefix("t1_").removeprefix("t24_")
        )
        _write_result(
            baseline_path,
            variant,
            prediction,
            target,
            valid,
            timestamps,
            station_ids,
            "not_applicable",
            fit_seconds=0.0,
            inference_seconds=persistence_inference_seconds,
            n_models=1,
        )

    fit_started = time.perf_counter()
    models, chosen_alphas = _fit_ridge_models(train_windows, station_ids)
    fit_seconds = time.perf_counter() - fit_started
    ridge_root = variant_root / "ridge_ar"

    inference_started = time.perf_counter()
    oracle_prediction = _predict_ridge(
        models, validation_windows, mean, std
    )
    oracle_inference_seconds = time.perf_counter() - inference_started
    _write_result(
        ridge_root / "era5_oracle",
        variant,
        oracle_prediction,
        target,
        target_valid,
        timestamps,
        station_ids,
        WEATHER_LABEL,
        fit_seconds=fit_seconds,
        inference_seconds=oracle_inference_seconds,
        n_models=len(models),
        chosen_alphas=chosen_alphas,
    )

    weather_lstm_root = ridge_root / "weather_lstm"
    seed_metrics: dict[int, dict[str, Any]] = {}
    skipped_seeds: dict[str, str] = {}
    checkpoint_tag = (
        "dynamic_srcmask_splitclk" if variant == "F" else "dynamic_srcmask"
    )
    for seed in SEEDS:
        checkpoint_path = (
            RESULTS_DIR
            / "phase3"
            / variant
            / checkpoint_tag
            / "weather_lstm"
            / f"seed_{seed}"
            / "best.pt"
        )
        if not checkpoint_path.is_file():
            message = f"missing required checkpoint: {checkpoint_path}"
            print(f"Skipping {variant} weather_lstm seed {seed}: {message}")
            skipped_seeds[str(seed)] = message
            continue

        inference_started = time.perf_counter()
        predicted_weather = _predict_weather_lstm(
            checkpoint_path, validation_dataset
        )
        prediction = _predict_ridge(
            models,
            validation_windows,
            mean,
            std,
            future_weather=predicted_weather,
        )
        inference_seconds = time.perf_counter() - inference_started
        seed_metrics[seed] = _write_result(
            weather_lstm_root / f"seed_{seed}",
            variant,
            prediction,
            target,
            target_valid,
            timestamps,
            station_ids,
            WEATHER_LSTM_LABEL,
            fit_seconds=0.0,
            inference_seconds=inference_seconds,
            n_models=len(models),
            chosen_alphas=chosen_alphas,
        )

    _write_seed_summary(
        weather_lstm_root / "summary_3seeds.json",
        seed_metrics,
        skipped_seeds,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run validation-only persistence and Ridge-AR baselines for D/F."
    )
    parser.add_argument(
        "--variant",
        choices=("D", "F", "both"),
        required=True,
    )
    args = parser.parse_args()
    variants = ("D", "F") if args.variant == "both" else (args.variant,)
    for variant in variants:
        _run_variant(variant)


if __name__ == "__main__":
    main()
