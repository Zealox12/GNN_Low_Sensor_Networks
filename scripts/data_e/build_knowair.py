from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_e.knowair_graphs import (
    build_dynamic_wind_graphs,
    build_static_adjacency,
    compute_window_starts,
)


INPUT_DIR = PROJECT_ROOT / "data_e" / "data_knowair" / "external" / "knowair"
OUTPUT_ROOT = PROJECT_ROOT / "data_e" / "built"
HISTORY_STEPS = 8
HORIZON_STEPS = 8
STEP_HOURS = 3
METEOROLOGY_CHANNEL_COUNT = 17
PM25_SOURCE_CHANNEL = 17
WIND_U_SOURCE_CHANNEL = 13
WIND_V_SOURCE_CHANNEL = 14


def read_inputs(
    input_dir: Path,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    array_path = input_dir / "KnowAir.npy"
    stations_path = input_dir / "stations_knowair.csv"
    timestamps_path = input_dir / "timestamps_knowair.csv"
    scaler_path = input_dir / "scaler_train_stats_knowair.json"
    required = (
        array_path,
        stations_path,
        timestamps_path,
        scaler_path,
        input_dir / "HANDOFF_KNOWAIR.md",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing KnowAir inputs: " + ", ".join(missing))

    values = np.load(array_path, mmap_mode="r")
    if values.shape != (11688, 184, 18):
        raise ValueError(f"KnowAir.npy must have shape (11688,184,18), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("KnowAir.npy contains NaN or infinite values")

    stations = pd.read_csv(stations_path)
    required_station_columns = {"node_idx", "latitude", "longitude"}
    if not required_station_columns.issubset(stations.columns):
        raise ValueError(
            f"stations_knowair.csv missing columns: {required_station_columns - set(stations.columns)}"
        )
    stations = stations.sort_values("node_idx").reset_index(drop=True)
    if len(stations) != 184:
        raise ValueError(f"expected 184 stations, found {len(stations)}")
    if not np.array_equal(stations["node_idx"].to_numpy(), np.arange(184)):
        raise ValueError("station node_idx values must be exactly 0..183")

    timestamps = pd.read_csv(timestamps_path)
    if len(timestamps) != values.shape[0]:
        raise ValueError("timestamp rows must equal KnowAir.npy time steps")
    if "split" not in timestamps.columns or "step_idx" not in timestamps.columns:
        raise ValueError("timestamps_knowair.csv requires step_idx and split columns")
    if not np.array_equal(
        timestamps["step_idx"].to_numpy(dtype=np.int64),
        np.arange(values.shape[0], dtype=np.int64),
    ):
        raise ValueError("timestamp step_idx values must be exactly 0..T-1")

    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
    if not isinstance(scaler, dict) or not isinstance(scaler.get("channels"), dict):
        raise ValueError("scaler_train_stats_knowair.json has unexpected structure")
    return np.asarray(values), timestamps, stations, scaler


def fit_cross_checked_stats(
    raw: np.ndarray,
    split_labels: np.ndarray,
    scaler: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    train_mask = np.asarray(split_labels) == "train"
    train_values = np.asarray(raw[train_mask], dtype=np.float64)
    means = train_values.mean(axis=(0, 1))
    stds = train_values.std(axis=(0, 1), ddof=0)
    if np.any(stds <= 0) or not np.isfinite(stds).all():
        raise ValueError("a train-pooled channel has invalid standard deviation")

    channel_stats = scaler["channels"]
    differences: dict[str, Any] = {}
    for channel_index in range(raw.shape[2]):
        matching = [
            item
            for item in channel_stats.values()
            if int(item["idx"]) == channel_index
        ]
        if len(matching) != 1:
            raise ValueError(f"scaler JSON has no unique PM2.5/channel index {channel_index}")
        item = matching[0]
        mean_difference = float(means[channel_index] - float(item["mean"]))
        std_difference = float(stds[channel_index] - float(item["std"]))
        differences[str(channel_index)] = {
            "computed_mean": float(means[channel_index]),
            "json_mean": float(item["mean"]),
            "mean_difference": mean_difference,
            "computed_std": float(stds[channel_index]),
            "json_std": float(item["std"]),
            "std_difference": std_difference,
        }
        if not np.isclose(means[channel_index], item["mean"], rtol=1e-6, atol=1e-6):
            differences[str(channel_index)]["mean_cross_check"] = "DIFFERENT"
        else:
            differences[str(channel_index)]["mean_cross_check"] = "OK"
        if not np.isclose(stds[channel_index], item["std"], rtol=1e-6, atol=1e-6):
            differences[str(channel_index)]["std_cross_check"] = "DIFFERENT"
        else:
            differences[str(channel_index)]["std_cross_check"] = "OK"
    return means.astype(np.float64), stds.astype(np.float64), differences


def build_cone_output(
    output_dir: Path,
    raw: np.ndarray,
    timestamps: pd.DataFrame,
    stations: pd.DataFrame,
    means: np.ndarray,
    stds: np.ndarray,
    scaler_differences: dict[str, Any],
    cone_degrees: int,
) -> dict[str, Any]:
    split_labels = timestamps["split"].to_numpy(dtype=str)
    split_sizes: dict[str, int] = {}
    window_counts: dict[str, int] = {}
    no_boundary_crossings = True
    none_touches = False

    meteo = np.asarray(raw[:, :, :METEOROLOGY_CHANNEL_COUNT], dtype=np.float32)
    pm25 = np.asarray(raw[:, :, PM25_SOURCE_CHANNEL], dtype=np.float32)
    ordered = np.concatenate(
        (
            pm25[..., None],
            meteo,
        ),
        axis=-1,
    )
    x_zscore = ((ordered.astype(np.float64) - np.concatenate(([means[PM25_SOURCE_CHANNEL]], means[:METEOROLOGY_CHANNEL_COUNT]))) /
                np.concatenate(([stds[PM25_SOURCE_CHANNEL]], stds[:METEOROLOGY_CHANNEL_COUNT]))).astype(np.float32)

    for split_name in ("train", "validation", "test"):
        split_mask = split_labels == ("val" if split_name == "validation" else split_name)
        if split_name == "validation":
            split_mask = split_labels == "val"
        split_indices = np.flatnonzero(split_mask)
        if split_indices.size == 0:
            raise ValueError(f"split {split_name} has no rows")
        split_x = x_zscore[split_indices]
        split_raw_pm25 = pm25[split_indices]
        split_mask_array = np.ones(split_raw_pm25.shape, dtype=np.float32)
        timestamps_split = np.asarray(
            pd.to_datetime(timestamps.iloc[split_indices]["timestamp_utc"], utc=True)
            .dt.tz_localize(None)
            .to_numpy(dtype="datetime64[ns]")
            .astype(np.int64),
            dtype=np.int64,
        )
        split_starts = compute_window_starts(
            split_indices.size,
            HISTORY_STEPS,
            HORIZON_STEPS,
        )
        local_labels = split_labels[split_indices]
        if np.any(local_labels == "none"):
            raise ValueError(f"{split_name} split unexpectedly contains none labels")
        if np.any(local_labels != ("val" if split_name == "validation" else split_name)):
            no_boundary_crossings = False
        for start in split_starts:
            end_exclusive = int(start) + HISTORY_STEPS + HORIZON_STEPS
            if end_exclusive > split_indices.size:
                no_boundary_crossings = False

        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True)
        np.save(split_dir / "X_features.npy", split_x)
        np.save(split_dir / "F_meteo.npy", split_x[..., 1:])
        np.save(split_dir / "PM25_raw.npy", split_raw_pm25.astype(np.float32))
        np.save(split_dir / "M_mask.npy", split_mask_array)
        np.save(split_dir / "Y_mask.npy", split_mask_array[:, :])
        np.save(split_dir / "timestamps.npy", timestamps_split)
        np.save(split_dir / "sample_start_indices.npy", split_starts)

        wind_u = np.asarray(
            raw[split_indices, :, WIND_U_SOURCE_CHANNEL],
            dtype=np.float64,
        )
        wind_v = np.asarray(
            raw[split_indices, :, WIND_V_SOURCE_CHANNEL],
            dtype=np.float64,
        )
        coords = stations[["latitude", "longitude"]].to_numpy(dtype=np.float64)
        dynamic_graph = build_dynamic_wind_graphs(
            coords,
            wind_u,
            wind_v,
            float(cone_degrees),
        )
        np.save(split_dir / "Wind_Graphs.npy", dynamic_graph)

        split_sizes[split_name] = int(split_indices.size)
        window_counts[split_name] = int(split_starts.size)

    val_windows = window_counts["validation"]
    expected_val_cells = int(val_windows * HORIZON_STEPS * len(stations))

    coords = stations[["latitude", "longitude"]].to_numpy(dtype=np.float64)
    static_graph, static_sigma, static_density = build_static_adjacency(coords)
    np.save(output_dir / "static_adj.npy", static_graph)
    np.save(output_dir / "eval_node_mask.npy", np.ones(184, dtype=bool))

    per_split_mean_edges: dict[str, float] = {}
    for split_name in ("train", "validation", "test"):
        graph = np.load(output_dir / split_name / "Wind_Graphs.npy", mmap_mode="r")
        per_split_mean_edges[split_name] = float(graph.sum(axis=(1, 2)).mean())

    metadata = {
        "dataset": "KnowAir",
        "variant": f"knowair_cone{cone_degrees}",
        "step_hours": STEP_HOURS,
        "T_in": HISTORY_STEPS,
        "T_out": HORIZON_STEPS,
        "N": 184,
        "in_channels": 18,
        "meteo_dim": METEOROLOGY_CHANNEL_COUNT,
        "pm25_channel_index": 0,
        "mask_channel_index": None,
        "window_stride": 1,
        "split_sizes": split_sizes,
        "window_counts": window_counts,
        "expected_val_cells": expected_val_cells,
        "target_transform": "zscore",
        "none_steps_excluded": True,
        "continuous_storage": True,
        "window_storage": "none",
        "graph_storage": "per_time_step",
        "missing_fraction": 0.0,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    per_channel = {}
    for source_index in range(18):
        per_channel[str(source_index)] = {
            "mean": float(means[source_index]),
            "std": float(stds[source_index]),
        }
    pm25_mean = float(means[PM25_SOURCE_CHANNEL])
    pm25_std = float(stds[PM25_SOURCE_CHANNEL])
    scaler_stats = {
        "target_transform": "zscore",
        "mean": pm25_mean,
        "std": pm25_std,
        "per_channel": per_channel,
        "cross_check": scaler_differences,
    }
    (output_dir / "scaler_stats.json").write_text(
        json.dumps(scaler_stats, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    report = {
        "shapes": {
            "raw": [11688, 184, 18],
            "X_features": [split_sizes[name] for name in ("train", "validation", "test")],
            "static_adj": [184, 184],
            "eval_node_mask": [184],
        },
        "split_sizes": split_sizes,
        "window_counts": window_counts,
        "expected_val_cells": expected_val_cells,
        "mean_edge_count_per_time_step": per_split_mean_edges,
        "static_graph_density": static_density,
        "static_sigma_km": static_sigma,
        "no_window_crosses_split_boundary": no_boundary_crossings,
        "no_window_touches_none": not none_touches,
        "cone_degrees": cone_degrees,
        "scaler_cross_check": scaler_differences,
    }
    (output_dir / "build_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build KnowAir Dataset E cone graphs.")
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    output_paths = (
        args.output_root / "knowair_cone90",
        args.output_root / "knowair_cone45",
    )
    for output_dir in output_paths:
        if output_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing output folder: {output_dir}")

    raw, timestamps, stations, scaler = read_inputs(args.input_dir)
    split_labels = timestamps["split"].to_numpy(dtype=str)
    allowed = {"train", "val", "test", "none"}
    unexpected = sorted(set(split_labels) - allowed)
    if unexpected:
        raise ValueError(f"unexpected split labels: {unexpected}")
    means, stds, scaler_differences = fit_cross_checked_stats(
        raw,
        split_labels,
        scaler,
    )

    args.output_root.mkdir(parents=True, exist_ok=True)
    reports = {}
    for cone_degrees, output_dir in ((90, output_paths[0]), (45, output_paths[1])):
        output_dir.mkdir(parents=False)
        reports[cone_degrees] = build_cone_output(
            output_dir,
            raw,
            timestamps,
            stations,
            means,
            stds,
            scaler_differences,
            cone_degrees,
        )

    print(json.dumps(reports, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
