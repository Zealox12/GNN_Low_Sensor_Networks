"""Locked test evaluation.

LOCKED_CONFIG.json schema:
{"variant":"C","seeds":[42,43,44],
 "settings":{"device":"cuda","batch_size":32,"use_weather_lstm":false},
 "checkpoints":{"42":"results/phase2/C/seed_42/best.pt", ...}}
Optional training settings in ``settings`` are checked against each run config.
"""

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import RESULTS_DIR

LOCKED_CONFIG_PATH = PROJECT_ROOT / "results" / "LOCKED_CONFIG.json"
LEGACY_RUN_MARKER_PATH = PROJECT_ROOT / "results" / "FINAL_TEST_STARTED"
RUN_MARKER_PATH = RESULTS_DIR / "FINAL_TEST_STARTED"
RAW_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "stages"
    / "stage1_raw_with_nan.csv"
)
WEATHER_MODES = {
    False: "oracle future weather (ERA5 actuals)",
    True: "predicted future weather (weather LSTM)",
}
SETTING_NAMES = {
    "device",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "grad_clip",
    "patience",
    "huber_delta",
    "weather_loss_weight",
    "use_weather_lstm",
}


def load_locked_config() -> dict[str, Any]:
    if not LOCKED_CONFIG_PATH.is_file():
        raise FileNotFoundError(
            f"Final test is locked. Create {LOCKED_CONFIG_PATH} yourself after "
            "approving the final choices."
        )
    config = json.loads(LOCKED_CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("LOCKED_CONFIG.json must contain a JSON object")
    variant = config.get("variant")
    seeds = config.get("seeds")
    settings = config.get("settings")
    checkpoints = config.get("checkpoints")
    if variant not in {"A", "B", "C"}:
        raise ValueError("Locked config variant must be A, B, or C")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(not isinstance(seed, int) or isinstance(seed, bool) for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Locked config seeds must be a non-empty unique integer list")
    if not isinstance(settings, dict) or not {"device", "batch_size", "use_weather_lstm"} <= settings.keys():
        raise ValueError(
            "Locked config settings must include device, batch_size, and use_weather_lstm"
        )
    unknown_settings = set(settings) - SETTING_NAMES
    if unknown_settings:
        raise ValueError(f"Unknown locked settings: {sorted(unknown_settings)}")
    if settings["device"] not in {"cuda", "cpu"}:
        raise ValueError("Locked settings device must be 'cuda' or 'cpu'")
    if not isinstance(settings["batch_size"], int) or settings["batch_size"] < 1:
        raise ValueError("Locked settings batch_size must be a positive integer")
    if not isinstance(settings["use_weather_lstm"], bool):
        raise ValueError("Locked setting use_weather_lstm must be boolean")
    if not isinstance(checkpoints, dict) or set(checkpoints) != {str(seed) for seed in seeds}:
        raise ValueError("checkpoints must map every locked seed to exactly one path")
    if any(not isinstance(path, str) or not path for path in checkpoints.values()):
        raise ValueError("Every checkpoint path must be a non-empty string")
    return config


def resolve_locked_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def validate_checkpoint_config(
    config: dict[str, Any],
    seed: int,
    settings: dict[str, Any],
    checkpoint_path: Path,
) -> dict[str, Any]:
    sidecar = checkpoint_path.parent / "config.json"
    if not sidecar.is_file():
        raise FileNotFoundError(f"Checkpoint run config not found: {sidecar}")
    run_config = json.loads(sidecar.read_text(encoding="utf-8"))
    if run_config.get("variant") != config["variant"]:
        raise ValueError(f"{sidecar} variant does not match LOCKED_CONFIG.json")
    if run_config.get("seed") != seed:
        raise ValueError(f"{sidecar} seed does not match LOCKED_CONFIG.json")
    if run_config.get("run_type") not in {"main", "ablation"}:
        raise ValueError(f"{sidecar} is not a trained run configuration")
    expected_weather = WEATHER_MODES[settings["use_weather_lstm"]]
    if run_config.get("weather_mode") != expected_weather:
        raise ValueError(f"{sidecar} weather mode does not match locked settings")
    hyperparameters = run_config.get("hyperparameters")
    if not isinstance(hyperparameters, dict):
        raise ValueError(f"{sidecar} has no hyperparameter snapshot")
    actual_values = {
        "device": run_config.get("device"),
        "batch_size": hyperparameters.get("batch_size"),
        "learning_rate": hyperparameters.get("learning_rate"),
        "weight_decay": hyperparameters.get("weight_decay"),
        "grad_clip": hyperparameters.get("grad_clip"),
        "patience": hyperparameters.get("patience"),
        "huber_delta": hyperparameters.get("huber_delta"),
        "weather_loss_weight": hyperparameters.get("weather_loss_weight"),
        "use_weather_lstm": bool(
            run_config.get("architecture", {}).get("use_weather_lstm")
        ),
    }
    mismatches = {
        key: (value, actual_values.get(key))
        for key, value in settings.items()
        if actual_values.get(key) != value
    }
    if mismatches:
        raise ValueError(f"{sidecar} differs from locked settings: {mismatches}")
    return run_config


def canonical_station(value: object) -> str:
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def raw_baselines(
    timestamps_start_ns: np.ndarray,
    station_ids: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    raw = pd.read_csv(RAW_PATH, parse_dates=["timestamp"])
    required_columns = {"timestamp", "station_id", "pm25"}
    if not required_columns.issubset(raw.columns):
        raise ValueError(
            f"Raw observations are missing columns: "
            f"{sorted(required_columns - set(raw.columns))}"
        )
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw["station_id"] = raw["station_id"].map(canonical_station)
    raw["pm25"] = pd.to_numeric(raw["pm25"], errors="coerce")
    if raw.duplicated(["timestamp", "station_id"]).any():
        raise ValueError("Raw observations have duplicate timestamp/station keys")
    wide = raw.pivot(index="timestamp", columns="station_id", values="pm25").sort_index()
    missing_stations = set(station_ids) - set(wide.columns)
    if missing_stations:
        raise ValueError(f"Raw observations lack stations: {sorted(missing_stations)}")

    sample_count = len(timestamps_start_ns)
    steps = np.arange(24, dtype=np.int64) * 3_600_000_000_000
    target_ns = timestamps_start_ns[:, None] + steps[None, :]
    yesterday = np.full((sample_count, 24, len(station_ids)), np.nan, dtype=np.float32)
    persistence = np.full_like(yesterday, np.nan)
    target_index_ns = pd.DatetimeIndex(wide.index).asi8
    observed_ns_by_station: dict[str, np.ndarray] = {}
    observed_values_by_station: dict[str, np.ndarray] = {}

    for station_index, station_id in enumerate(station_ids):
        series = wide[station_id].to_numpy(dtype=np.float64)
        yesterday_ns = target_ns - 24 * 3_600_000_000_000
        yesterday_positions = np.searchsorted(target_index_ns, yesterday_ns)
        clipped_positions = np.clip(yesterday_positions, 0, len(target_index_ns) - 1)
        exact = (
            (yesterday_positions < len(target_index_ns))
            & (target_index_ns[clipped_positions] == yesterday_ns)
        )
        yesterday_values = series[clipped_positions]
        yesterday[:, :, station_index] = np.where(
            exact & np.isfinite(yesterday_values), yesterday_values, np.nan
        )

        observed = np.isfinite(series)
        observed_ns_by_station[station_id] = target_index_ns[observed]
        observed_values_by_station[station_id] = series[observed]
        if not observed.any():
            continue
        origin_ns = timestamps_start_ns - 3_600_000_000_000
        last_positions = np.searchsorted(
            observed_ns_by_station[station_id], origin_ns, side="right"
        ) - 1
        available = last_positions >= 0
        values = np.full(sample_count, np.nan, dtype=np.float64)
        values[available] = observed_values_by_station[station_id][
            last_positions[available]
        ]
        persistence[:, :, station_index] = values[:, None]
    return yesterday, persistence


def metric(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict[str, float | int]:
    selected_target = target[valid].astype(np.float64)
    selected_prediction = prediction[valid].astype(np.float64)
    count = int(selected_target.size)
    if count == 0:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "r2": float("nan")}
    error = selected_prediction - selected_target
    total = np.square(selected_target - selected_target.mean()).sum()
    r2 = 1.0 - np.square(error).sum() / total if total > 0 else float("nan")
    return {
        "n": count,
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "r2": float(r2),
    }


def metric_rows(
    method: str,
    prediction: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    timestamps: np.ndarray,
    station_ids: list[str],
    variant: str,
    seed: int | str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def append(scope: str, value: str, scope_mask: np.ndarray) -> None:
        rows.append(
            {
                "split": "test",
                "variant": variant,
                "seed": seed,
                "method": method,
                "scope": scope,
                "scope_value": value,
                **metric(prediction, target, scope_mask),
            }
        )

    append("overall", "", valid)
    for station_index, station_id in enumerate(station_ids):
        selected = np.zeros_like(valid, dtype=bool)
        selected[:, :, station_index] = valid[:, :, station_index]
        append("station", station_id, selected)
    for step in range(24):
        selected = np.zeros_like(valid, dtype=bool)
        selected[:, step, :] = valid[:, step, :]
        append("horizon", str(step + 1), selected)

    month_values = pd.to_datetime(timestamps.reshape(-1), utc=True).strftime("%Y-%m")
    month_matrix = np.asarray(month_values).reshape(valid.shape[:2])
    for month in sorted(set(month_values)):
        selected = valid & (month_matrix == month)[:, :, None]
        append("month", month, selected)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_test_figures(
    output_dir: Path,
    metrics: list[dict[str, Any]],
    predictions: dict[str, np.ndarray],
    target: np.ndarray,
    valid: np.ndarray,
    timestamps: np.ndarray,
    station_ids: list[str],
) -> None:
    overall = [
        row for row in metrics if row["scope"] == "overall" and row["seed"] != "all"
    ]
    methods = list(dict.fromkeys(row["method"] for row in overall))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="white")
    for axis, name in zip(axes, ("mae", "rmse", "r2")):
        values = []
        labels = []
        for method in methods:
            selected = [row[name] for row in overall if row["method"] == method]
            values.append(float(np.nanmean(selected)))
            labels.append(method)
        axis.bar(np.arange(len(labels)), values, color="#4C78A8")
        axis.set_xticks(np.arange(len(labels)), labels, rotation=25, ha="right")
        axis.set_ylabel("R²" if name == "r2" else f"{name.upper()} (µg/m³)")
        axis.set_title(f"Test {name.upper()}")
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Locked final test metrics (masked-valid targets)")
    fig.tight_layout()
    fig.savefig(output_dir / "test_metrics.png", dpi=200, facecolor="white")
    plt.close(fig)

    first_model = next(iter(predictions))
    time_values = pd.to_datetime(timestamps[:, 0], utc=True)
    fig, axes = plt.subplots(
        len(station_ids), 1, figsize=(14, max(9, len(station_ids) * 2.2)),
        sharex=True, facecolor="white",
    )
    for station_index, (axis, station_id) in enumerate(zip(axes, station_ids)):
        axis.plot(
            time_values,
            np.where(valid[:, 0, station_index], target[:, 0, station_index], np.nan),
            color="black",
            linewidth=0.9,
            label="Actual",
        )
        for name, prediction in predictions.items():
            axis.plot(
                time_values,
                np.where(valid[:, 0, station_index], prediction[:, 0, station_index], np.nan),
                linewidth=0.8,
                alpha=0.8,
                label=name,
            )
        axis.set_ylabel("PM2.5 (µg/m³)")
        axis.set_title(f"Station {station_id}")
        axis.grid(True, alpha=0.25)
        if station_index == 0:
            axis.legend(fontsize=8, ncol=3)
    axes[-1].set_xlabel("Target time (UTC)")
    fig.suptitle(f"Locked final test, horizon 1 — {first_model}")
    fig.tight_layout()
    fig.savefig(output_dir / "test_timeseries.png", dpi=200, facecolor="white")
    plt.close(fig)


def run_final_test(config: dict[str, Any]) -> Path:
    settings = config["settings"]
    if settings["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Locked CUDA device is unavailable; no fallback is allowed.")
    device = torch.device(settings["device"])
    variant = config["variant"]
    data_dir = PROJECT_ROOT / "data" / "processed" / {
        "A": "data_A_baseline",
        "B": "data_B_log_transform",
        "C": "data_C_clipped_log_transform",
    }[variant]

    checkpoints: dict[int, tuple[Path, dict[str, Any], dict[str, Any]]] = {}
    for seed in config["seeds"]:
        checkpoint_path = resolve_locked_path(config["checkpoints"][str(seed)])
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Locked checkpoint not found: {checkpoint_path}")
        run_config = validate_checkpoint_config(
            config, seed, settings, checkpoint_path
        )
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if checkpoint.get("seed") != seed:
            raise ValueError(f"{checkpoint_path} checkpoint seed does not match lock")
        if checkpoint.get("model_config", {}).get("use_weather_lstm") != settings["use_weather_lstm"]:
            raise ValueError(f"{checkpoint_path} architecture differs from locked weather mode")
        checkpoints[seed] = (checkpoint_path, checkpoint, run_config)

    started_at = datetime.now(timezone.utc)
    timestamp_label = started_at.strftime("%Y%m%d_%H%M%S")
    existing_marker = next(
        (
            path
            for path in (RUN_MARKER_PATH, LEGACY_RUN_MARKER_PATH)
            if path.exists()
        ),
        None,
    )
    if existing_marker is not None:
        raise FileExistsError(
            f"Final test was already started ({existing_marker}); refusing a second run."
        )
    RUN_MARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RUN_MARKER_PATH.open("x", encoding="utf-8") as marker:
        marker.write(started_at.isoformat() + "\n")
    output_dir = RESULTS_DIR / f"final_test_{timestamp_label}"
    output_dir.mkdir(parents=False, exist_ok=False)

    weather_mode = WEATHER_MODES[settings["use_weather_lstm"]]
    transform_variant, mean, std = load_target_transform(data_dir)
    if transform_variant != variant:
        raise ValueError("Dataset variant does not match LOCKED_CONFIG.json")
    dataset = HandoffDataset(data_dir, "test", allow_test_split=True)
    loader = DataLoader(
        dataset,
        batch_size=settings["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    target = inverse_transform(np.asarray(dataset.y), variant, mean, std)
    valid = (np.asarray(dataset.mask) > 0) & np.isfinite(target)
    if not valid.any():
        raise ValueError("The locked test split contains no masked-valid targets")
    timestamp_starts = np.load(
        data_dir / "test" / "timestamps_target_start.npy", mmap_mode="r"
    ).astype(np.int64)
    if len(timestamp_starts) != len(dataset):
        raise ValueError("Test timestamps do not match the dataset sample count")
    timestamps_ns = (
        timestamp_starts[:, None]
        + np.arange(24, dtype=np.int64)[None, :] * 3_600_000_000_000
    )
    timestamps = timestamps_ns.astype("datetime64[ns]")
    station_path = data_dir / "stations_selected.csv"
    with station_path.open(encoding="utf-8", newline="") as file:
        station_rows = sorted(csv.DictReader(file), key=lambda row: int(row["node_id"]))
    station_ids = [canonical_station(row["station_id"]) for row in station_rows]

    yesterday, persistence = raw_baselines(timestamp_starts, station_ids)
    predictions: dict[str, np.ndarray] = {}
    all_metrics: list[dict[str, Any]] = []
    for seed, (checkpoint_path, checkpoint, run_config) in checkpoints.items():
        model = WindGatedSTGNN.from_config(checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        predicted_batches: list[np.ndarray] = []
        with torch.no_grad():
            for features, adjacency, future_meteo, _, _ in loader:
                future = None if model.use_weather_lstm else future_meteo.to(device)
                output = model(
                    features.to(device, non_blocking=True),
                    adjacency.to(device, non_blocking=True),
                    future,
                )
                predicted_batches.append(output.cpu().numpy())
        prediction = inverse_transform(
            np.concatenate(predicted_batches, axis=0), variant, mean, std
        )
        if prediction.shape != target.shape:
            raise ValueError(f"Unexpected forecast shape from {checkpoint_path}")
        method = f"model_{variant}_seed_{seed}"
        predictions[method] = prediction
        all_metrics.extend(
            metric_rows(
                method, prediction, target, valid, timestamps, station_ids, variant, seed
            )
        )
        paired_valid = valid & np.isfinite(yesterday)
        all_metrics.extend(
            metric_rows(
                f"{method}_yesterday_observed_subset",
                prediction,
                target,
                paired_valid,
                timestamps,
                station_ids,
                variant,
                seed,
            )
        )
    predictions["same_hour_yesterday_observed"] = yesterday
    predictions["last_observed_persistence"] = persistence
    paired_valid = valid & np.isfinite(yesterday)
    all_metrics.extend(
        metric_rows(
            "same_hour_yesterday_observed",
            yesterday,
            target,
            paired_valid,
            timestamps,
            station_ids,
            variant,
            "common",
        )
    )
    persistence_valid = valid & np.isfinite(persistence)
    all_metrics.extend(
        metric_rows(
            "last_observed_persistence",
            persistence,
            target,
            persistence_valid,
            timestamps,
            station_ids,
            variant,
            "common",
        )
    )
    summary_methods = sorted({row["method"] for row in all_metrics})
    for method in summary_methods:
        method_rows = [
            row for row in all_metrics
            if row["method"] == method and row["scope"] == "overall"
        ]
        for metric_name in ("mae", "rmse", "r2"):
            values = np.asarray([row[metric_name] for row in method_rows], dtype=np.float64)
            all_metrics.append(
                {
                    "split": "test",
                    "variant": variant,
                    "seed": "all",
                    "method": method,
                    "scope": "overall_seed_summary",
                    "scope_value": metric_name,
                    "n": len(values),
                    "mae": float(np.nanmean(values)) if metric_name == "mae" else "",
                    "rmse": float(np.nanmean(values)) if metric_name == "rmse" else "",
                    "r2": float(np.nanmean(values)) if metric_name == "r2" else "",
                    "mean": float(np.nanmean(values)),
                    "std": float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0,
                }
            )

    write_csv(output_dir / "metrics.csv", all_metrics)
    (output_dir / "run_record.json").write_text(
        json.dumps(
            {
                "started_at_utc": started_at.isoformat(),
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    cwd=PROJECT_ROOT,
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.strip(),
                "locked_config": str(LOCKED_CONFIG_PATH),
                "variant": variant,
                "seeds": config["seeds"],
                "weather_mode": weather_mode,
                "checkpoint_configs": {
                    str(seed): run_config
                    for seed, (_, _, run_config) in checkpoints.items()
                },
            },
            indent=2,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    save_test_figures(
        output_dir,
        all_metrics,
        predictions,
        target,
        valid,
        timestamps,
        station_ids,
    )
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the locked final test evaluation once."
    )
    parser.parse_args()
    config = load_locked_config()
    output_dir = run_final_test(config)
    print(f"Final test completed once: {output_dir}")


if __name__ == "__main__":
    main()
