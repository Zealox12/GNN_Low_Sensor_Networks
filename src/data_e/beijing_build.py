from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_e.knowair_graphs import (
    circular_angular_difference,
    compute_window_starts,
    haversine_km,
    pairwise_bearings,
)


SPLITS = ("train", "validation", "test")
EXPECTED_SPLIT_SIZES = {
    "train": 6637,
    "validation": 1422,
    "test": 1423,
}
EXPECTED_WINDOW_COUNTS = {
    "train": 6590,
    "validation": 1375,
    "test": 1376,
}
INPUT_VARIABLES = (
    "pm25_wang_interp",
    "pm25_raw",
    "pm25_observed_mask",
    "temp",
    "press",
    "rh",
    "u_wind",
    "v_wind",
)
METEO_CHANNELS = ("temp", "press", "rh", "u_wind", "v_wind")
TARGET_STATION_KEYS = {
    "beibuxinqu",
    "mentougou",
    "pinggu",
    "tiantan",
    "yungang",
}
VARIANT_DEFINITIONS = (
    ("beijing_N34", "N34", False),
    ("beijing_N17", "N17", False),
    ("beijing_N10", "N10", False),
    ("beijing_N05", "N05", False),
    ("beijing_N34_burst", "N34", True),
    ("beijing_N05_burst", "N05", True),
)
HISTORY_STEPS = 24
HORIZON_STEPS = 24
STEP_HOURS = 1
BURST_MISSING_SHARE = 0.162
BURST_MEAN_RUN_HOURS = 24
BURST_MAX_RUN_HOURS = 112
RANDOM_SEED = 42


def _as_bool(value: Any) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().casefold() in {"true", "1", "yes"}


def _station_key(row: pd.Series) -> str:
    if "station_key" in row.index and pd.notna(row["station_key"]):
        return str(row["station_key"])
    return str(row["station_id"]).removesuffix("_aq")


def target_station_mask(stations: pd.DataFrame) -> np.ndarray:
    if "is_target" not in stations:
        raise ValueError("stations_beijing.csv must contain is_target")
    return stations["is_target"].map(_as_bool).to_numpy(dtype=bool)


def make_station_subsets(
    stations: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> dict[str, np.ndarray]:
    ordered = stations.sort_values("node_idx").reset_index(drop=True)
    node_indices = ordered["node_idx"].to_numpy(dtype=np.int64)
    if not np.array_equal(node_indices, np.arange(node_indices.size)):
        raise ValueError("station node_idx values must be contiguous from zero")
    targets = target_station_mask(ordered)
    target_indices = node_indices[targets]
    non_target_indices = node_indices[~targets]
    if target_indices.size != 5 or non_target_indices.size != 29:
        raise ValueError("Beijing subsets require five targets and 29 non-targets")
    target_keys = {
        _station_key(row)
        for _, row in ordered.loc[targets].iterrows()
    }
    if target_keys != TARGET_STATION_KEYS:
        raise ValueError(
            "is_target stations differ from the required Beijing targets: "
            f"{sorted(target_keys)}"
        )

    permutation = np.random.default_rng(seed).permutation(non_target_indices)
    n05 = np.sort(target_indices)
    n10 = np.sort(np.concatenate((target_indices, permutation[:5])))
    n17 = np.sort(np.concatenate((n10, permutation[5:12])))
    n34 = node_indices.copy()
    subsets = {"N05": n05, "N10": n10, "N17": n17, "N34": n34}
    if not (
        set(n05).issubset(n10)
        and set(n10).issubset(n17)
        and set(n17).issubset(n34)
    ):
        raise AssertionError("generated station subsets are not strictly nested")
    if not all(set(target_indices).issubset(subset) for subset in subsets.values()):
        raise AssertionError("a station subset omitted a target station")
    return subsets


def pivot_beijing_frame(
    frame: pd.DataFrame,
    stations: pd.DataFrame,
) -> dict[str, Any]:
    required = {
        "timestamp_utc",
        "node_idx",
        "split",
        *INPUT_VARIABLES,
    }
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"aligned Beijing parquet is missing columns: {sorted(missing_columns)}"
        )
    ordered_stations = stations.sort_values("node_idx").reset_index(drop=True)
    node_indices = ordered_stations["node_idx"].to_numpy(dtype=np.int64)
    if not np.array_equal(node_indices, np.arange(node_indices.size)):
        raise ValueError("station node_idx values must be contiguous from zero")

    aligned = frame.copy()
    aligned["timestamp_utc"] = pd.to_datetime(
        aligned["timestamp_utc"],
        utc=True,
        errors="raise",
    )
    aligned["node_idx"] = pd.to_numeric(
        aligned["node_idx"],
        errors="raise",
    ).astype(np.int64)
    aligned["split"] = aligned["split"].astype(str)
    if aligned.duplicated(["timestamp_utc", "node_idx"]).any():
        raise ValueError("parquet contains duplicate timestamp_utc/node_idx rows")
    if set(aligned["node_idx"].unique()) != set(node_indices):
        raise ValueError("parquet node_idx values do not match stations_beijing.csv")
    if set(aligned["split"].unique()) != set(SPLITS):
        raise ValueError(
            f"split values must be {SPLITS}, got {sorted(aligned['split'].unique())}"
        )

    times = pd.DatetimeIndex(
        aligned["timestamp_utc"].drop_duplicates().sort_values()
    )
    rows_per_time = aligned.groupby("timestamp_utc").size().reindex(times)
    if rows_per_time.isna().any() or not (rows_per_time == node_indices.size).all():
        raise ValueError("every timestamp must contain exactly one row per station")
    split_per_time = (
        aligned.groupby("timestamp_utc", sort=False)["split"]
        .nunique()
        .reindex(times)
    )
    if split_per_time.isna().any() or not (split_per_time == 1).all():
        raise ValueError("all stations at a timestamp must have the same split")
    split_labels = (
        aligned.drop_duplicates("timestamp_utc")
        .set_index("timestamp_utc")["split"]
        .reindex(times)
        .astype(str)
        .tolist()
    )
    split_runs: list[tuple[str, int]] = []
    for label in split_labels:
        if split_runs and split_runs[-1][0] == label:
            previous_label, previous_count = split_runs[-1]
            split_runs[-1] = (previous_label, previous_count + 1)
        else:
            split_runs.append((label, 1))
    if [label for label, _ in split_runs] != list(SPLITS):
        raise ValueError("train, validation, and test must be contiguous in time order")
    if times.size > 1 and not np.all(np.diff(times.asi8) == 3_600_000_000_000):
        raise ValueError("timestamp_utc must be a contiguous hourly grid")

    values_by_name: dict[str, np.ndarray] = {}
    for name in INPUT_VARIABLES:
        pivoted = aligned.pivot(
            index="timestamp_utc",
            columns="node_idx",
            values=name,
        ).reindex(index=times, columns=node_indices)
        values_by_name[name] = pivoted.to_numpy(dtype=np.float64)

    timestamps = times.tz_convert(None).to_numpy(dtype="datetime64[ns]")
    return {
        "timestamps": timestamps,
        "split_labels": np.asarray(split_labels, dtype=object),
        "node_indices": node_indices,
        "values": values_by_name,
    }


def compute_scaler_stats(
    pivoted: dict[str, Any],
    scaler_source: dict[str, Any],
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    source_channels = scaler_source.get("channels")
    if not isinstance(source_channels, dict):
        raise ValueError("scaler_train_stats_beijing.json needs a channels object")
    train_mask = np.asarray(pivoted["split_labels"]) == "train"
    if not np.any(train_mask):
        raise ValueError("no training timestamps found")

    stats: dict[str, dict[str, float]] = {}
    comparisons: dict[str, Any] = {}
    train_observed = np.asarray(
        pivoted["values"]["pm25_observed_mask"][train_mask],
        dtype=np.float64,
    )
    train_raw = np.asarray(
        pivoted["values"]["pm25_raw"][train_mask],
        dtype=np.float64,
    )
    if (
        not np.isfinite(train_observed).all()
        or not np.isin(train_observed, (0.0, 1.0)).all()
    ):
        raise ValueError("training pm25_observed_mask must contain only 0/1")
    observed_pm25 = (
        (train_observed == 1.0) & np.isfinite(train_raw)
    )
    if not observed_pm25.any():
        raise ValueError("no finite observed training PM2.5 values")

    dense_train = np.asarray(
        pivoted["values"]["pm25_wang_interp"][train_mask],
        dtype=np.float64,
    )
    dense_train = dense_train[np.isfinite(dense_train)]
    if dense_train.size == 0:
        raise ValueError("no finite dense training PM2.5 values")
    dense_mean = float(dense_train.mean())
    dense_std = float(dense_train.std(ddof=0))
    dense_reference = source_channels.get("pm25_wang_interp")
    if isinstance(dense_reference, dict):
        source_dense_mean = float(dense_reference["mean"])
        source_dense_std = float(dense_reference["std"])
        comparisons["pm25_wang_interp_dense_reference"] = {
            "computed_mean": dense_mean,
            "source_mean": source_dense_mean,
            "mean_difference": dense_mean - source_dense_mean,
            "computed_std": dense_std,
            "source_std": source_dense_std,
            "std_difference": dense_std - source_dense_std,
            "asserted": False,
        }

    for name in ("pm25_raw", *METEO_CHANNELS):
        values = np.asarray(
            pivoted["values"][name][train_mask],
            dtype=np.float64,
        ).reshape(-1)
        finite = np.isfinite(values)
        if name == "pm25_raw":
            values = values[observed_pm25.reshape(-1)]
        else:
            values = values[finite]
        if name in METEO_CHANNELS and not finite.all():
            raise ValueError(f"training meteorology {name} contains NaN or infinity")
        if values.size == 0:
            raise ValueError(f"no finite training values for {name}")
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
            raise ValueError(f"invalid computed training statistics for {name}")
        if name not in source_channels:
            raise ValueError(
                f"scaler_train_stats_beijing.json has no channel {name!r}"
            )
        reference = source_channels[name]
        source_mean = float(reference["mean"])
        source_std = float(reference["std"])
        mean_difference = mean - source_mean
        std_difference = std - source_std
        mean_matches = bool(
            np.isclose(mean, source_mean, rtol=1e-6, atol=0.0)
        )
        std_matches = bool(np.isclose(std, source_std, rtol=1e-6, atol=0.0))
        comparisons[name] = {
            "computed_mean": mean,
            "source_mean": source_mean,
            "mean_difference": mean_difference,
            "computed_std": std,
            "source_std": source_std,
            "std_difference": std_difference,
            "mean_matches_within_1e-6_relative": mean_matches,
            "std_matches_within_1e-6_relative": std_matches,
            "asserted": True,
        }
        if not mean_matches or not std_matches:
            raise ValueError(
                f"{name} training statistics differ from scaler source: "
                f"mean diff={mean_difference:.12g}, "
                f"std diff={std_difference:.12g}"
            )
        stats[name] = {"mean": mean, "std": std}

    return stats, comparisons


def build_beijing_dynamic_graphs(
    coordinates: np.ndarray,
    u_wind: np.ndarray,
    v_wind: np.ndarray,
) -> np.ndarray:
    coordinates = np.asarray(coordinates, dtype=np.float64)
    u = np.asarray(u_wind, dtype=np.float64)
    v = np.asarray(v_wind, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("coordinates must have shape (N,2)")
    if u.ndim != 2 or v.shape != u.shape or u.shape[1] != coordinates.shape[0]:
        raise ValueError("u_wind and v_wind must both have shape (T,N)")
    if not np.isfinite(u).all() or not np.isfinite(v).all():
        raise ValueError("raw meteorological u/v wind must be finite")

    bearings = pairwise_bearings(coordinates)
    no_self_edges = ~np.eye(coordinates.shape[0], dtype=bool)
    graphs = np.zeros(
        (u.shape[0], coordinates.shape[0], coordinates.shape[0]),
        dtype=np.uint8,
    )
    for time_index in range(u.shape[0]):
        active_senders = (u[time_index] != 0.0) | (v[time_index] != 0.0)
        wind_to = (
            np.degrees(np.arctan2(u[time_index], v[time_index])) + 360.0
        ) % 360.0
        within_cone = circular_angular_difference(
            bearings,
            wind_to[:, None],
        ) <= 90.0
        graphs[time_index] = (
            within_cone
            & no_self_edges
            & active_senders[:, None]
        ).astype(np.uint8)
        np.fill_diagonal(graphs[time_index], 1)
    return graphs


def build_beijing_static_adjacency(
    coordinates: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    distances = haversine_km(coordinates)
    node_count = distances.shape[0]
    off_diagonal_mask = ~np.eye(node_count, dtype=bool)
    off_diagonal = distances[off_diagonal_mask]
    sigma = float(off_diagonal.std(ddof=0))
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("Beijing station distances must have positive variance")
    adjacency = np.exp(-np.square(distances) / (sigma * sigma)).astype(np.float32)
    np.fill_diagonal(adjacency, 1.0)
    nearest = np.where(off_diagonal_mask, distances, np.inf).min(axis=1)
    mean_spacing = float(off_diagonal.mean())
    mean_nearest = float(nearest.mean())
    return adjacency, sigma, mean_spacing, mean_nearest


def _available_runs(available: np.ndarray) -> list[tuple[int, int]]:
    indices = np.flatnonzero(available)
    if indices.size == 0:
        return []
    boundaries = np.flatnonzero(np.diff(indices) > 1) + 1
    groups = np.split(indices, boundaries)
    return [(int(group[0]), int(group[-1]) + 1) for group in groups]


def inject_burst_outages(
    x_features: np.ndarray,
    m_mask: np.ndarray,
    rng: np.random.Generator,
    *,
    target_missing_share: float = BURST_MISSING_SHARE,
    mean_run_hours: int = BURST_MEAN_RUN_HOURS,
    max_run_hours: int = BURST_MAX_RUN_HOURS,
) -> dict[str, float | int]:
    """Inject non-overlapping outages into one station's X and input mask."""
    if x_features.ndim != 3 or x_features.shape[1] != 1 or x_features.shape[2] != 7:
        raise ValueError("burst injection expects X with shape (T,1,7)")
    if m_mask.shape != x_features.shape[:2]:
        raise ValueError("M_mask must match the time and station dimensions of X")
    if not 0.0 <= target_missing_share <= 1.0:
        raise ValueError("target_missing_share must be between zero and one")
    if mean_run_hours < 1 or max_run_hours < 1:
        raise ValueError("burst run lengths must be positive")

    available = np.asarray(m_mask[:, 0] > 0.0, dtype=bool).copy()
    total_hours = available.size
    native_missing_count = int((~available).sum())
    target_missing_count = int(math.ceil(target_missing_share * total_hours))
    needed = max(0, target_missing_count - native_missing_count)
    injected = np.zeros(total_hours, dtype=bool)
    run_lengths: list[int] = []
    probability = 1.0 / float(mean_run_hours)

    while needed > 0:
        drawn_length = min(int(rng.geometric(probability)), max_run_hours)
        desired_length = min(drawn_length, needed)
        runs = _available_runs(available)
        eligible = [
            (start, end)
            for start, end in runs
            if end - start >= desired_length
        ]
        actual_length = desired_length
        if not eligible:
            longest = max((end - start for start, end in runs), default=0)
            if longest == 0:
                raise RuntimeError("not enough observed input cells for burst target")
            actual_length = min(desired_length, longest)
            eligible = [
                (start, end)
                for start, end in runs
                if end - start >= actual_length
            ]

        number_of_starts = sum(
            end - start - actual_length + 1
            for start, end in eligible
        )
        selected_offset = int(rng.integers(number_of_starts))
        selected_start = -1
        for start, end in eligible:
            choices = end - start - actual_length + 1
            if selected_offset < choices:
                selected_start = start + selected_offset
                break
            selected_offset -= choices
        if selected_start < 0:
            raise RuntimeError("failed to choose a non-overlapping burst interval")

        selected_end = selected_start + actual_length
        available[selected_start:selected_end] = False
        injected[selected_start:selected_end] = True
        needed -= actual_length
        run_lengths.append(actual_length)

    if np.any(injected & (m_mask[:, 0] <= 0.0)):
        raise AssertionError("burst injection overlapped a native missing cell")
    x_features[injected, 0, 0] = 0.0
    x_features[injected, 0, 6] = 1.0
    m_mask[:, 0] = available.astype(np.float32)

    achieved_missing_count = int((~available).sum())
    injected_count = int(injected.sum())
    return {
        "native_missing_cells": native_missing_count,
        "injected_cells": injected_count,
        "achieved_missing_cells": achieved_missing_count,
        "native_missing_share": float(native_missing_count / total_hours),
        "injected_share": float(injected_count / total_hours),
        "achieved_share": float(achieved_missing_count / total_hours),
        "number_of_injected_runs": len(run_lengths),
        "mean_run_length": (
            float(np.mean(run_lengths)) if run_lengths else 0.0
        ),
        "max_run_length": max(run_lengths, default=0),
    }


def _window_mask_count(mask: np.ndarray, starts: np.ndarray) -> int:
    target_indices = (
        starts[:, None]
        + HISTORY_STEPS
        + np.arange(HORIZON_STEPS, dtype=np.int64)[None, :]
    )
    return int(np.asarray(mask)[target_indices].sum())


def _make_split_arrays(
    raw: dict[str, np.ndarray],
    timestamps: np.ndarray,
    coordinates: np.ndarray,
    target_node_mask: np.ndarray,
    stats: dict[str, dict[str, float]],
    original_node_indices: np.ndarray,
    *,
    split_name: str,
    split_index: int,
    burst: bool,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    pm25_dense = np.asarray(raw["pm25_wang_interp"], dtype=np.float64)
    finite_pm25 = np.isfinite(pm25_dense)
    if finite_pm25.any():
        if float(np.nanmax(pm25_dense)) > 1000.0:
            raise ValueError(f"{split_name} pm25_wang_interp exceeds 1000")
        if float(np.nanmin(pm25_dense)) < 0.0:
            raise ValueError(f"{split_name} pm25_wang_interp is below zero")
    else:
        raise ValueError(f"{split_name} has no finite dense PM2.5 values")

    pm_mean = stats["pm25_raw"]["mean"]
    pm_std = stats["pm25_raw"]["std"]
    pm25_z = np.zeros(pm25_dense.shape, dtype=np.float32)
    pm25_z[finite_pm25] = (
        (pm25_dense[finite_pm25] - pm_mean) / pm_std
    ).astype(np.float32)
    m_mask = finite_pm25.astype(np.float32)

    standardized_meteo: dict[str, np.ndarray] = {}
    for name in METEO_CHANNELS:
        values = np.asarray(raw[name], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"{split_name} meteorology {name} contains NaN")
        standardized_meteo[name] = (
            (values - stats[name]["mean"]) / stats[name]["std"]
        ).astype(np.float32)

    x_features = np.zeros(
        (pm25_dense.shape[0], pm25_dense.shape[1], 7),
        dtype=np.float32,
    )
    x_features[..., 0] = pm25_z
    for channel_index, name in enumerate(METEO_CHANNELS, start=1):
        x_features[..., channel_index] = standardized_meteo[name]
    x_features[..., 6] = 1.0 - m_mask
    f_meteo = np.stack(
        [standardized_meteo[name] for name in METEO_CHANNELS],
        axis=-1,
    ).astype(np.float32)

    target_nodes = np.asarray(target_node_mask, dtype=bool)
    target_broadcast = target_nodes[None, :]
    dense_finite = finite_pm25
    observed_mask_source = np.asarray(raw["pm25_observed_mask"])
    if (
        not np.isfinite(observed_mask_source).all()
        or not np.isin(observed_mask_source, (0.0, 1.0)).all()
    ):
        raise ValueError("pm25_observed_mask must contain only finite 0/1 values")
    y_target_z = pm25_z.copy()
    observed_cells = observed_mask_source == 1.0
    y_mask = (observed_cells & target_broadcast).astype(np.float32)
    y_mask_dense = (dense_finite & target_broadcast).astype(np.float32)
    y_mask_allnodes = observed_cells.astype(np.float32)

    per_station_burst: dict[str, Any] = {}
    for local_index, original_index in enumerate(original_node_indices):
        native_mask = m_mask[:, local_index] > 0.0
        if burst:
            station_rng = np.random.default_rng(
                np.random.SeedSequence(
                    [seed, split_index, int(original_index)]
                )
            )
            station_report = inject_burst_outages(
                x_features[:, local_index:local_index + 1, :],
                m_mask[:, local_index:local_index + 1],
                station_rng,
            )
            per_station_burst[str(int(original_index))] = station_report
        else:
            native_missing = int((~native_mask).sum())
            total_hours = int(native_mask.size)
            per_station_burst[str(int(original_index))] = {
                "native_missing_cells": native_missing,
                "injected_cells": 0,
                "achieved_missing_cells": native_missing,
                "native_missing_share": native_missing / total_hours,
                "injected_share": 0.0,
                "achieved_share": native_missing / total_hours,
                "number_of_injected_runs": 0,
                "mean_run_length": 0.0,
                "max_run_length": 0,
            }

    starts = compute_window_starts(
        pm25_dense.shape[0],
        HISTORY_STEPS,
        HORIZON_STEPS,
    )
    for start in starts:
        if int(start) + HISTORY_STEPS + HORIZON_STEPS > pm25_dense.shape[0]:
            raise AssertionError(f"{split_name} has a cross-boundary window")
    graphs = build_beijing_dynamic_graphs(
        coordinates,
        np.asarray(raw["u_wind"], dtype=np.float64),
        np.asarray(raw["v_wind"], dtype=np.float64),
    )
    arrays = {
        "X_features": x_features,
        "F_meteo": f_meteo,
        "Y_target_z": y_target_z,
        "PM25_raw": pm25_dense.astype(np.float32),
        "M_mask": m_mask,
        "Y_mask": y_mask,
        "Y_mask_dense": y_mask_dense,
        "Y_mask_allnodes": y_mask_allnodes,
        "Wind_Graphs": graphs.astype(np.uint8, copy=False),
        "timestamps": np.asarray(timestamps, dtype="datetime64[ns]"),
        "sample_start_indices": starts.astype(np.int64, copy=False),
    }
    if not np.isfinite(arrays["X_features"]).all():
        raise ValueError(f"{split_name} X_features contains NaN or infinity")
    finite_target = np.isfinite(arrays["PM25_raw"])
    if not np.allclose(
        arrays["Y_target_z"][finite_target].astype(np.float64) * pm_std + pm_mean,
        arrays["PM25_raw"][finite_target],
        rtol=1e-5,
        atol=1e-4,
    ):
        raise ValueError(f"{split_name} PM25_raw inverse transform check failed")

    station_total_cells = int(pm25_dense.shape[0] * pm25_dense.shape[1])
    native_cells = sum(
        int(item["native_missing_cells"])
        for item in per_station_burst.values()
    )
    injected_cells = sum(
        int(item["injected_cells"])
        for item in per_station_burst.values()
    )
    achieved_cells = sum(
        int(item["achieved_missing_cells"])
        for item in per_station_burst.values()
    )
    total_runs = sum(
        int(item["number_of_injected_runs"])
        for item in per_station_burst.values()
    )
    run_length_sum = sum(
        float(item["mean_run_length"])
        * int(item["number_of_injected_runs"])
        for item in per_station_burst.values()
    )
    max_run_length = max(
        (
            int(item["max_run_length"])
            for item in per_station_burst.values()
        ),
        default=0,
    )
    split_report = {
        "split_size": int(pm25_dense.shape[0]),
        "window_count": int(starts.size),
        "no_window_crosses_split": True,
        "pm25_wang_interp_max": float(np.nanmax(pm25_dense)),
        "meteorology_no_nan": True,
        "native_missing_share": native_cells / station_total_cells,
        "injected_share": injected_cells / station_total_cells,
        "achieved_missing_share": achieved_cells / station_total_cells,
        "number_of_injected_runs": total_runs,
        "mean_run_length": run_length_sum / total_runs if total_runs else 0.0,
        "max_run_length": max_run_length,
        "target_station_observed_share": (
            _window_mask_count(y_mask, starts)
            / max(
                1,
                int(
                    starts.size
                    * HORIZON_STEPS
                    * np.count_nonzero(target_nodes)
                ),
            )
        ),
        "burst_per_station": per_station_burst,
        "mean_edges_per_time_step": float(
            graphs.sum(axis=(1, 2)).mean()
        ),
    }
    return arrays, split_report


def build_variant_arrays(
    pivoted: dict[str, Any],
    stations: pd.DataFrame,
    node_idx_original: np.ndarray,
    stats: dict[str, dict[str, float]],
    *,
    variant_name: str,
    burst: bool = False,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    ordered_stations = stations.sort_values("node_idx").reset_index(drop=True)
    all_node_indices = ordered_stations["node_idx"].to_numpy(dtype=np.int64)
    selected_nodes = np.asarray(node_idx_original, dtype=np.int64)
    if selected_nodes.ndim != 1 or selected_nodes.size == 0:
        raise ValueError("node_idx_original must be a non-empty 1-D array")
    if not set(selected_nodes).issubset(set(all_node_indices)):
        raise ValueError("subset contains node_idx values absent from stations")
    if not np.array_equal(selected_nodes, np.sort(selected_nodes)):
        raise ValueError("subset nodes must retain original node_idx order")
    column_positions = np.asarray(
        [int(np.flatnonzero(all_node_indices == node)[0]) for node in selected_nodes],
        dtype=np.int64,
    )
    selected_stations = ordered_stations.iloc[column_positions].reset_index(drop=True)
    targets = target_station_mask(selected_stations)
    coordinates = selected_stations[["latitude", "longitude"]].to_numpy(
        dtype=np.float64
    )
    static_adjacency, sigma, mean_spacing, mean_nearest = (
        build_beijing_static_adjacency(coordinates)
    )

    labels = np.asarray(pivoted["split_labels"], dtype=object)
    split_data: dict[str, dict[str, np.ndarray]] = {}
    split_reports: dict[str, Any] = {}
    split_sizes: dict[str, int] = {}
    window_counts: dict[str, int] = {}
    for split_index, split_name in enumerate(SPLITS):
        time_indices = np.flatnonzero(labels == split_name)
        if time_indices.size == 0 or (
            time_indices.size > 1
            and not np.all(np.diff(time_indices) == 1)
        ):
            raise ValueError(f"{split_name} timestamps are not one contiguous block")
        raw_split = {
            name: np.asarray(values[time_indices][:, column_positions])
            for name, values in pivoted["values"].items()
        }
        arrays, split_report = _make_split_arrays(
            raw_split,
            pivoted["timestamps"][time_indices],
            coordinates,
            targets,
            stats,
            selected_nodes,
            split_name=split_name,
            split_index=split_index,
            burst=burst,
            seed=seed,
        )
        split_data[split_name] = arrays
        split_reports[split_name] = split_report
        split_sizes[split_name] = int(time_indices.size)
        window_counts[split_name] = int(arrays["sample_start_indices"].size)

    validation = split_data["validation"]
    expected_val_cells = _window_mask_count(
        validation["Y_mask"],
        validation["sample_start_indices"],
    )
    expected_val_cells_dense = _window_mask_count(
        validation["Y_mask_dense"],
        validation["sample_start_indices"],
    )
    validation_target_cells = int(
        validation["sample_start_indices"].size
        * HORIZON_STEPS
        * np.count_nonzero(targets)
    )
    observed_val_share = (
        expected_val_cells / validation_target_cells
        if validation_target_cells
        else 0.0
    )
    observed_share_by_split = {
        split_name: float(
            split_reports[split_name]["target_station_observed_share"]
        )
        for split_name in SPLITS
    }

    edge_total = sum(
        int(data["Wind_Graphs"].sum())
        for data in split_data.values()
    )
    step_total = sum(
        int(data["Wind_Graphs"].shape[0])
        for data in split_data.values()
    )
    native_cells = sum(
        int(report["native_missing_share"] * report["split_size"] * len(selected_nodes))
        for report in split_reports.values()
    )
    injected_cells = sum(
        int(report["injected_share"] * report["split_size"] * len(selected_nodes))
        for report in split_reports.values()
    )
    achieved_cells = sum(
        int(report["achieved_missing_share"] * report["split_size"] * len(selected_nodes))
        for report in split_reports.values()
    )
    all_cells = sum(
        int(report["split_size"] * len(selected_nodes))
        for report in split_reports.values()
    )
    mean_run_total = sum(
        float(report["mean_run_length"])
        * int(report["number_of_injected_runs"])
        for report in split_reports.values()
    )
    all_run_count = sum(
        int(report["number_of_injected_runs"])
        for report in split_reports.values()
    )
    max_run_length = max(
        int(report["max_run_length"])
        for report in split_reports.values()
    )
    target_ids = [
        str(row["station_id"])
        for _, row in selected_stations.loc[targets].iterrows()
    ]
    metadata = {
        "dataset": "Beijing",
        "variant": variant_name,
        "step_hours": STEP_HOURS,
        "T_in": HISTORY_STEPS,
        "T_out": HORIZON_STEPS,
        "N": int(len(selected_nodes)),
        "in_channels": 7,
        "meteo_dim": 5,
        "pm25_channel_index": 0,
        "mask_channel_index": 6,
        "mask_is_missing": True,
        "window_stride": 1,
        "split_sizes": split_sizes,
        "window_counts": window_counts,
        "expected_val_cells": expected_val_cells,
        "expected_val_cells_dense": expected_val_cells_dense,
        "observed_share_validation_target_cells": observed_val_share,
        "target_station_observed_share_by_split": observed_share_by_split,
        "mean_station_spacing_km": mean_spacing,
        "mean_nearest_neighbour_km": mean_nearest,
        "static_sigma_km": sigma,
        "station_ids": selected_stations["station_id"].astype(str).tolist(),
        "target_station_ids": target_ids,
        "channel_order": [
            "pm25_dense_z",
            "temp_z",
            "press_z",
            "rh_z",
            "u_wind_z",
            "v_wind_z",
            "imputed_flag",
        ],
        "meteo_channel_order": list(METEO_CHANNELS),
        "continuous_storage": True,
        "window_storage": "none",
        "wind_graph_storage": "per_time_step_uint8",
    }
    aggregate_missing = {
        "native_missing_share": native_cells / all_cells,
        "injected_share": injected_cells / all_cells,
        "achieved_missing_share": achieved_cells / all_cells,
        "number_of_injected_runs": all_run_count,
        "mean_run_length": (
            mean_run_total / all_run_count if all_run_count else 0.0
        ),
        "max_run_length": max_run_length,
    }
    report = {
        "variant": variant_name,
        "burst_variant": burst,
        "node_idx_original": selected_nodes.tolist(),
        "target_station_ids": target_ids,
        "split_checks": split_reports,
        "missing_shares": aggregate_missing,
        "mean_edges_per_time_step": edge_total / step_total,
        "wind_source_note": (
            "Raw physical-unit u_wind/v_wind from the aligned, gap-filled "
            "meteorology; 15 donor weather stations serve 34 air-quality "
            "stations, so neighboring stations often share identical wind series."
        ),
    }
    summary = {
        "variant": variant_name,
        "N": int(len(selected_nodes)),
        "mean_station_spacing_km": mean_spacing,
        "mean_nearest_neighbour_km": mean_nearest,
        "window_counts": window_counts,
        "expected_val_cells": expected_val_cells,
        "expected_val_cells_dense": expected_val_cells_dense,
        "target_station_observed_share_by_split": observed_share_by_split,
        "mean_edges_per_time_step": edge_total / step_total,
        "missing_shares": aggregate_missing,
    }
    return {
        "split_data": split_data,
        "metadata": metadata,
        "build_report": report,
        "summary": summary,
        "stations_selected": selected_stations,
        "node_idx_original": selected_nodes,
        "eval_node_mask": targets.astype(bool),
        "static_adj": static_adjacency,
    }


def validate_source(
    pivoted: dict[str, Any],
    stations: pd.DataFrame,
) -> None:
    if len(pivoted["timestamps"]) != sum(EXPECTED_SPLIT_SIZES.values()):
        raise ValueError(
            f"expected 9482 timestamps, found {len(pivoted['timestamps'])}"
        )
    for split_name in SPLITS:
        split_length = int(
            np.count_nonzero(pivoted["split_labels"] == split_name)
        )
        if split_length != EXPECTED_SPLIT_SIZES[split_name]:
            raise ValueError(
                f"{split_name} has {split_length} timestamps; "
                f"expected {EXPECTED_SPLIT_SIZES[split_name]}"
            )
        starts = compute_window_starts(
            split_length,
            HISTORY_STEPS,
            HORIZON_STEPS,
        )
        if starts.size != EXPECTED_WINDOW_COUNTS[split_name]:
            raise ValueError(
                f"{split_name} has {starts.size} windows; "
                f"expected {EXPECTED_WINDOW_COUNTS[split_name]}"
            )
        pm25 = pivoted["values"]["pm25_wang_interp"][
            pivoted["split_labels"] == split_name
        ]
        raw_pm25 = pivoted["values"]["pm25_raw"][
            pivoted["split_labels"] == split_name
        ]
        observed_mask = pivoted["values"]["pm25_observed_mask"][
            pivoted["split_labels"] == split_name
        ]
        if (
            not np.isfinite(observed_mask).all()
            or not np.isin(observed_mask, (0.0, 1.0)).all()
        ):
            raise ValueError(
                f"{split_name} pm25_observed_mask must contain only 0/1"
            )
        if np.any((observed_mask == 1.0) & ~np.isfinite(raw_pm25)):
            raise ValueError(
                f"{split_name} has observed PM2.5 cells with non-finite pm25_raw"
            )
        if not np.isfinite(pm25).any():
            raise ValueError(f"{split_name} has no finite pm25_wang_interp")
        if float(np.nanmax(pm25)) > 1000.0:
            raise ValueError(f"{split_name} pm25_wang_interp exceeds 1000")
        if float(np.nanmin(pm25)) < 0.0:
            raise ValueError(f"{split_name} pm25_wang_interp is below zero")
        for name in METEO_CHANNELS:
            values = pivoted["values"][name][
                pivoted["split_labels"] == split_name
            ]
            if not np.isfinite(values).all():
                raise ValueError(f"{split_name} meteorology {name} contains NaN")
    if len(stations) != 34:
        raise ValueError(f"expected 34 stations, found {len(stations)}")


def _scaler_output(stats: dict[str, dict[str, float]]) -> dict[str, Any]:
    return {
        "target_transform": "zscore",
        "mean": stats["pm25_raw"]["mean"],
        "std": stats["pm25_raw"]["std"],
        "per_channel": {
            name: {"mean": values["mean"], "std": values["std"]}
            for name, values in stats.items()
        },
        "source": "scaler_train_stats_beijing.json, cross-checked from train",
    }


def _write_variant(
    output_dir: Path,
    prepared: dict[str, Any],
    scaler_stats: dict[str, Any],
    scaler_comparison: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=False, exist_ok=False)
    prepared["stations_selected"].to_csv(
        output_dir / "stations_selected.csv",
        index=False,
    )
    np.save(
        output_dir / "node_idx_original.npy",
        prepared["node_idx_original"].astype(np.int64),
    )
    np.save(output_dir / "static_adj.npy", prepared["static_adj"])
    np.save(
        output_dir / "eval_node_mask.npy",
        prepared["eval_node_mask"].astype(bool),
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(
            prepared["metadata"],
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "scaler_stats.json").write_text(
        json.dumps(scaler_stats, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    build_report = dict(prepared["build_report"])
    build_report["scaler_cross_check"] = scaler_comparison
    (output_dir / "build_report.json").write_text(
        json.dumps(
            build_report,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    for split_name, arrays in prepared["split_data"].items():
        split_dir = output_dir / split_name
        split_dir.mkdir()
        for name, values in arrays.items():
            np.save(split_dir / f"{name}.npy", values, allow_pickle=False)


def build_beijing(
    input_dir: Path,
    output_root: Path,
) -> dict[str, Any]:
    input_dir = Path(input_dir)
    output_root = Path(output_root)
    required_inputs = (
        input_dir / "beijing_34_aligned.parquet",
        input_dir / "stations_beijing.csv",
        input_dir / "scaler_train_stats_beijing.json",
        input_dir / "HANDOFF_BEIJING.md",
    )
    missing_inputs = [str(path) for path in required_inputs if not path.is_file()]
    if missing_inputs:
        raise FileNotFoundError("Missing Beijing inputs: " + ", ".join(missing_inputs))

    output_names = [definition[0] for definition in VARIANT_DEFINITIONS]
    summary_path = output_root / "beijing_build_summary.json"
    existing_outputs = [
        output_root / name
        for name in output_names
        if (output_root / name).exists()
    ]
    if summary_path.exists():
        existing_outputs.append(summary_path)
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite Beijing outputs: "
            + ", ".join(str(path) for path in existing_outputs)
        )

    stations = pd.read_csv(required_inputs[1]).sort_values(
        "node_idx"
    ).reset_index(drop=True)
    aligned_frame = pd.read_parquet(required_inputs[0])
    scaler_source = json.loads(required_inputs[2].read_text(encoding="utf-8-sig"))
    if not isinstance(scaler_source, dict):
        raise ValueError("scaler_train_stats_beijing.json must be a JSON object")
    pivoted = pivot_beijing_frame(aligned_frame, stations)
    validate_source(pivoted, stations)
    stats, scaler_comparison = compute_scaler_stats(pivoted, scaler_source)
    for channel, comparison in scaler_comparison.items():
        _log = (
            f"scaler {channel}: mean_diff={comparison['mean_difference']:.12g} "
            f"std_diff={comparison['std_difference']:.12g}"
        )
        print(_log, flush=True)

    subsets = make_station_subsets(stations)
    names = {name: subset for name, subset in subsets.items()}
    if not (
        set(names["N05"]).issubset(names["N10"])
        and set(names["N10"]).issubset(names["N17"])
        and set(names["N17"]).issubset(names["N34"])
    ):
        raise AssertionError("station subset nesting check failed")
    output_root.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    target_reference: list[str] | None = None
    expected_cells_reference: int | None = None
    expected_dense_reference: int | None = None
    for variant_name, subset_name, burst in VARIANT_DEFINITIONS:
        prepared = build_variant_arrays(
            pivoted,
            stations,
            subsets[subset_name],
            stats,
            variant_name=variant_name,
            burst=burst,
        )
        metadata = prepared["metadata"]
        target_ids = metadata["target_station_ids"]
        if target_reference is None:
            target_reference = target_ids
            expected_cells_reference = int(metadata["expected_val_cells"])
            expected_dense_reference = int(metadata["expected_val_cells_dense"])
        if target_ids != target_reference:
            raise AssertionError(
                f"{variant_name} does not preserve the same target stations"
            )
        if int(metadata["expected_val_cells"]) != expected_cells_reference:
            raise AssertionError(
                f"{variant_name} expected_val_cells differs across variants"
            )
        if int(metadata["expected_val_cells_dense"]) != expected_dense_reference:
            raise AssertionError(
                f"{variant_name} expected_val_cells_dense differs across variants"
            )
        _write_variant(
            output_root / variant_name,
            prepared,
            _scaler_output(stats),
            scaler_comparison,
        )
        summary_rows.append(prepared["summary"])
        print(f"built {variant_name}", flush=True)

    summary = {
        "table": summary_rows,
        "cross_variant_checks": {
            "same_five_target_stations": True,
            "expected_val_cells_identical": True,
            "expected_val_cells_dense_identical": True,
            "nested_subsets": True,
        },
        "scaler_cross_check": scaler_comparison,
        "wind_source_note": (
            "Raw physical-unit u_wind/v_wind from the aligned, gap-filled "
            "meteorology; 15 donor weather stations serve 34 air-quality "
            "stations, so neighboring stations often share identical wind series."
        ),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary
