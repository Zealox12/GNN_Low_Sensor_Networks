import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VARIANTS = {
    "A": "data_A_baseline",
    "B": "data_B_log_transform",
    "C": "data_C_clipped_log_transform",
}
SPLITS = ("train", "validation", "test")
ARRAY_NAMES = (
    "X_history",
    "Y_target",
    "Y_target_raw",
    "Y_mask",
    "Future_Meteo",
    "Wind_Graphs",
    "sample_start_indices",
    "timestamps_history_start",
    "timestamps_target_start",
)
HISTORY = 24
HORIZON = 24
MAX_FILL_GAP_HOURS = 6


def causal_forward_fill(
    values: np.ndarray, max_gap_hours: int = MAX_FILL_GAP_HOURS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward-fill [time, node, feature] data; never use a later observation."""
    if values.ndim != 3:
        raise ValueError(f"expected values with shape (time,node,feature), got {values.shape}")
    if max_gap_hours < 0:
        raise ValueError("max_gap_hours cannot be negative")

    filled = np.zeros(values.shape, dtype=np.float64)
    missing = ~np.isfinite(values)
    unfillable = np.zeros(values.shape, dtype=bool)
    last_values = np.zeros(values.shape[1:], dtype=np.float64)
    last_seen = np.full(values.shape[1:], -max_gap_hours - 1, dtype=np.int64)

    for time_index in range(values.shape[0]):
        observed = ~missing[time_index]
        last_values[observed] = values[time_index][observed]
        last_seen[observed] = time_index
        filled[time_index][observed] = values[time_index][observed]

        absent = missing[time_index]
        age = time_index - last_seen
        can_fill = absent & (age <= max_gap_hours)
        filled[time_index][can_fill] = last_values[can_fill]
        unfillable[time_index] = absent & ~can_fill

    return filled.astype(np.float32), missing, unfillable


def fit_variant_statistics(
    frame: pd.DataFrame,
    variant: str,
    training_end_exclusive: pd.Timestamp,
) -> dict[str, Any]:
    """Fit statistics only on observed source rows before the train cutoff."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    observed_train = frame.loc[
        (frame["timestamp"] < training_end_exclusive) & frame["pm25"].notna()
    ]
    if observed_train.empty:
        raise ValueError("training interval has no observed PM2.5 values")

    pm25 = observed_train["pm25"].to_numpy(dtype=np.float64)
    clip_upper = None
    q1 = q3 = iqr = None
    if variant == "C":
        q1, q3 = np.quantile(pm25, (0.25, 0.75))
        iqr = q3 - q1
        clip_upper = q3 + 3.0 * iqr
        transformed_pm25 = np.log1p(np.minimum(pm25, clip_upper))
    elif variant == "B":
        transformed_pm25 = np.log1p(pm25)
    else:
        transformed_pm25 = pm25

    statistics: dict[str, Any] = {
        "pm25": {
            "transform": {"A": "identity", "B": "log1p", "C": "clip_then_log1p"}[variant],
            "clip_upper": None if clip_upper is None else float(clip_upper),
            "q1": None if q1 is None else float(q1),
            "q3": None if q3 is None else float(q3),
            "iqr": None if iqr is None else float(iqr),
            "mean": float(transformed_pm25.mean()),
            "std": float(transformed_pm25.std()),
            "observed_count": int(pm25.size),
        }
    }
    for column in ("temperature_2m", "relative_humidity_2m", "wind_speed"):
        values = frame.loc[
            (frame["timestamp"] < training_end_exclusive) & frame[column].notna(),
            column,
        ].to_numpy(dtype=np.float64)
        if values.size == 0:
            raise ValueError(f"training interval has no observed {column} values")
        statistics[column] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "observed_count": int(values.size),
        }

    for name, item in statistics.items():
        if item["std"] <= 0 or not np.isfinite(item["std"]):
            raise ValueError(f"invalid training-only standard deviation for {name}: {item['std']}")
    return statistics


def transform_target(
    raw: np.ndarray,
    variant: str,
    statistics: dict[str, Any],
    split: str,
) -> np.ndarray:
    """Transform valid raw PM2.5 targets and preserve missing targets as NaN."""
    values = np.asarray(raw, dtype=np.float64)
    result = np.full(values.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(values)
    transformed = values.copy()
    pm_stats = statistics["pm25"]
    if variant == "C" and split == "train":
        transformed[valid] = np.minimum(transformed[valid], pm_stats["clip_upper"])
    if variant in {"B", "C"}:
        transformed[valid] = np.log1p(transformed[valid])
    result[valid] = (
        (transformed[valid] - pm_stats["mean"]) / pm_stats["std"]
    ).astype(np.float32)
    return result


def _bearing_degrees(source: np.ndarray, target: np.ndarray) -> float:
    lat1, lon1 = np.deg2rad(source)
    lat2, lon2 = np.deg2rad(target)
    delta_lon = lon2 - lon1
    east = np.sin(delta_lon) * np.cos(lat2)
    north = (
        np.cos(lat1) * np.sin(lat2)
        - np.sin(lat1) * np.cos(lat2) * np.cos(delta_lon)
    )
    return float((np.rad2deg(np.arctan2(east, north)) + 360.0) % 360.0)


def reconstruct_wind_graphs(
    station_coordinates: np.ndarray,
    wind_direction_from: np.ndarray,
    half_angle_deg: float = 45.0,
) -> np.ndarray:
    """Build A[source,target] from per-source meteorological wind direction."""
    if not np.isfinite(half_angle_deg) or not 0.0 <= half_angle_deg <= 180.0:
        raise ValueError("half_angle_deg must be finite and between 0 and 180")
    node_count = station_coordinates.shape[0]
    if wind_direction_from.ndim != 2 or wind_direction_from.shape[1] != node_count:
        raise ValueError("wind direction must have shape (time,nodes)")
    bearings = np.zeros((node_count, node_count), dtype=np.float64)
    for source_index in range(node_count):
        for target_index in range(node_count):
            bearings[source_index, target_index] = _bearing_degrees(
                station_coordinates[source_index], station_coordinates[target_index]
            )

    graphs = np.zeros((wind_direction_from.shape[0], node_count, node_count), dtype=np.int8)
    for time_index, directions in enumerate(wind_direction_from):
        wind_toward = (directions + 180.0) % 360.0
        angular_difference = (bearings - wind_toward[:, None] + 180.0) % 360.0 - 180.0
        graphs[time_index] = (
            np.abs(angular_difference) <= half_angle_deg
        ).astype(np.int8)
        np.fill_diagonal(graphs[time_index], 1)
    return graphs


def _read_inputs(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict]]:
    frame = pd.read_csv(
        processed_dir / "stages" / "stage1_raw_with_nan.csv",
        parse_dates=["timestamp"],
    )
    stations = pd.read_csv(processed_dir / "stations_selected.csv").sort_values("node_id")
    if stations["node_id"].tolist() != list(range(len(stations))):
        raise ValueError("station node_id values must be contiguous and ordered from zero")
    frame = frame.sort_values(["timestamp", "node_id"]).reset_index(drop=True)
    metadata = {
        variant: json.loads(
            (processed_dir / folder / "metadata.json").read_text(encoding="utf-8")
        )
        for variant, folder in VARIANTS.items()
    }
    return frame, stations, metadata


def _check_shared_boundaries(metadata: dict[str, dict]) -> dict[str, list[int]]:
    boundaries = metadata["A"]["split"]["boundaries_hour_indices"]
    for variant in ("B", "C"):
        if metadata[variant]["split"]["boundaries_hour_indices"] != boundaries:
            raise ValueError("variant split boundaries differ; refusing to rebuild")
    return boundaries


def _metadata_for_variant(
    original: dict,
    variant: str,
    statistics: dict[str, Any],
    train_interval: dict[str, Any],
    imputed_fraction: dict[str, Any],
    graph_report: dict[str, Any],
) -> dict[str, Any]:
    metadata = dict(original)
    pm_stats = statistics["pm25"]
    metadata["pm25"] = {
        **original["pm25"],
        "transform": {
            **original["pm25"]["transform"],
            "variant": variant,
            "transform": {"A": "identity", "B": "log1p", "C": "log1p"}[variant],
            "clip_upper": pm_stats["clip_upper"],
            "q1": pm_stats["q1"],
            "q3": pm_stats["q3"],
            "iqr": pm_stats["iqr"],
            "mean": pm_stats["mean"],
            "std": pm_stats["std"],
            "observed_count": pm_stats["observed_count"],
            "clip_rule": "Q3 + 3 * IQR, fitted on observed training PM2.5 only" if variant == "C" else None,
        },
        "normalization_stats_fit_on": "observed raw training rows only",
    }
    metadata["other_feature_zscore_stats_train_only"] = {
        name: {
            "mean": statistics[name]["mean"],
            "std": statistics[name]["std"],
            "observed_count": statistics[name]["observed_count"],
            "constant_or_empty": False,
        }
        for name in ("temperature_2m", "relative_humidity_2m", "wind_speed")
    }
    metadata["fit_interval"] = train_interval
    metadata["weather_wind_scaling_fit_on"] = "observed raw training rows only"
    metadata["imputation"] = {
        "method": "causal forward fill only; no interpolation and no backfill",
        "max_forward_fill_gap_hours": MAX_FILL_GAP_HOURS,
        "applies_to": "all historical input features and all variants",
        "unfillable_value": "zero in normalized feature space with imputed_flag=1",
        "imputed_fraction_by_split_and_station": imputed_fraction,
        "future_information_used": False,
    }
    metadata["target_space"] = {
        "A": "identity PM2.5 followed by training-only z-score for train, validation, and test",
        "B": "log1p PM2.5 followed by training-only z-score for train, validation, and test",
        "C": (
            "train targets use clip(Q3+3*IQR) then log1p and training-only z-score; "
            "validation/test targets use un-clipped log1p then the same training-only z-score"
        ),
    }[variant]
    metadata["early_stopping_validation_loss"] = {
        "A": "masked Huber loss on identity PM2.5 targets standardized with training-only statistics",
        "B": "masked Huber loss on log1p PM2.5 targets standardized with training-only statistics",
        "C": (
            "masked Huber loss on un-clipped log1p validation PM2.5 targets, standardized "
            "with the mean and standard deviation fit on clipped-log training targets"
        ),
    }[variant]
    if variant == "C":
        old_clip = original["pm25"]["transform"]["clip_upper"]
        metadata["clip_threshold_comparison"] = {
            "old": {
                "q1": original["pm25"]["transform"]["q1"],
                "q3": original["pm25"]["transform"]["q3"],
                "clip_upper": old_clip,
            },
            "new": {
                "q1": pm_stats["q1"],
                "q3": pm_stats["q3"],
                "clip_upper": pm_stats["clip_upper"],
                "fit_interval": train_interval,
            },
            "applied_to_training_pm25_history_inputs": True,
            "applied_to_training_pm25_targets": True,
            "validation_test_inputs_and_targets_unclipped": True,
        }
    metadata["graph_reconstruction_audit"] = graph_report
    metadata["arrays"] = {"per_split": list(ARRAY_NAMES)}
    return metadata


def refresh_variant_metadata(processed_dir: Path, output_dir: Path) -> None:
    """Refresh generated metadata without rebuilding or changing any array files."""
    frame, stations, source_metadata = _read_inputs(Path(processed_dir))
    boundaries = _check_shared_boundaries(source_metadata)
    timestamps = pd.DatetimeIndex(sorted(frame["timestamp"].unique()))
    train_end = timestamps[boundaries["train"][1] - 1] + pd.Timedelta(hours=1)
    rebuilt_graphs = reconstruct_wind_graphs(
        stations[["latitude", "longitude"]].to_numpy(dtype=np.float64),
        frame.pivot(index="timestamp", columns="node_id", values="wind_dir")
        .reindex(index=timestamps, columns=stations["node_id"])
        .to_numpy(dtype=np.float64),
    )
    graph_report = _graph_agreement(
        Path(processed_dir),
        rebuilt_graphs,
        boundaries,
        len(stations),
        int(frame["wind_dir"].isna().sum()),
    )
    for variant, folder in VARIANTS.items():
        statistics = fit_variant_statistics(frame, variant, train_end)
        fractions: dict[str, Any] = {}
        for split in SPLITS:
            x = np.load(
                Path(output_dir) / folder / split / "X_history.npy", mmap_mode="r"
            )
            flags = x[..., 6] > 0
            fractions[split] = {
                "overall": float(flags.mean()),
                "by_station": {
                    str(int(station.station_id)): float(flags[:, :, index].mean())
                    for index, station in stations.iterrows()
                },
            }
        interval = {
            "fit_split": "train",
            "hour_indices_start_inclusive": boundaries["train"][0],
            "hour_indices_end_exclusive": boundaries["train"][1],
            "start_inclusive": timestamps[boundaries["train"][0]].isoformat(),
            "end_exclusive": train_end.isoformat(),
            "observed_only": True,
            "validation_and_test_excluded": True,
        }
        metadata = _metadata_for_variant(
            source_metadata[variant],
            variant,
            statistics,
            interval,
            fractions,
            graph_report,
        )
        (Path(output_dir) / folder / "metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def build_variants(
    processed_dir: Path = PROCESSED_DIR,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    processed_dir = Path(processed_dir)
    output_dir = Path(output_dir) if output_dir is not None else processed_dir.parent / "processed_v2"
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {output_dir}")

    frame, stations, source_metadata = _read_inputs(processed_dir)
    boundaries = _check_shared_boundaries(source_metadata)
    timestamp_index = pd.DatetimeIndex(sorted(frame["timestamp"].unique()))
    if not timestamp_index.is_unique or not timestamp_index.is_monotonic_increasing:
        raise ValueError("source timestamps must be unique and chronological")
    if len(timestamp_index) != boundaries["test"][1]:
        raise ValueError(
            f"source has {len(timestamp_index)} hours but metadata ends at {boundaries['test'][1]}"
        )
    if not np.all(np.diff(timestamp_index.asi8) == 3_600_000_000_000):
        raise ValueError("source timestamps must be consecutive hourly samples")

    expected_rows = len(timestamp_index) * len(stations)
    if len(frame) != expected_rows:
        raise ValueError(f"expected {expected_rows} station-hour rows, got {len(frame)}")
    if frame.duplicated(["timestamp", "node_id"]).any():
        raise ValueError("source contains duplicate station-hour rows")
    if not set(frame["node_id"].unique()) == set(stations["node_id"]):
        raise ValueError("source node IDs do not match stations_selected.csv")

    pivoted = {
        name: frame.pivot(index="timestamp", columns="node_id", values=name)
        .reindex(index=timestamp_index, columns=stations["node_id"])
        .to_numpy(dtype=np.float64)
        for name in (
            "pm25",
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed",
            "wind_dir",
        )
    }
    raw_history = np.stack(
        [pivoted[name] for name in ("pm25", "temperature_2m", "relative_humidity_2m", "wind_speed", "wind_dir")],
        axis=-1,
    )
    filled_history, missing_history, unfillable_history = causal_forward_fill(raw_history)

    boundary_stop = boundaries["train"][1]
    training_end_exclusive = timestamp_index[boundary_stop - 1] + pd.Timedelta(hours=1)
    station_coordinates = stations[["latitude", "longitude"]].to_numpy(dtype=np.float64)
    rebuilt_graphs = reconstruct_wind_graphs(station_coordinates, pivoted["wind_dir"])
    graph_report = _graph_agreement(
        processed_dir,
        rebuilt_graphs,
        boundaries,
        len(stations),
        int(np.count_nonzero(~np.isfinite(pivoted["wind_dir"]))),
    )

    output_dir.mkdir(parents=False, exist_ok=False)
    reports: dict[str, Any] = {}
    for variant, folder in VARIANTS.items():
        variant_output = output_dir / folder
        variant_output.mkdir()
        statistics = fit_variant_statistics(frame, variant, training_end_exclusive)
        imputed_fractions: dict[str, Any] = {}
        variant_reports: dict[str, Any] = {}
        for split in SPLITS:
            start, stop = boundaries[split]
            sample_starts = np.arange(start, stop - HISTORY - HORIZON + 1, dtype=np.int64)
            if sample_starts.size != source_metadata[variant]["split"]["window_sample_counts"][split]:
                raise ValueError(f"{variant}/{split}: generated unexpected sample count")
            (variant_output / split).mkdir()
            window_indices = sample_starts[:, None] + np.arange(HISTORY)[None, :]
            target_indices = sample_starts[:, None] + HISTORY + np.arange(HORIZON)[None, :]

            pm_values = filled_history[window_indices, :, 0].copy()
            if variant == "C" and split == "train":
                pm_values = np.minimum(pm_values, statistics["pm25"]["clip_upper"])
            if variant in {"B", "C"}:
                pm_values = np.log1p(pm_values)
            pm_values = (pm_values - statistics["pm25"]["mean"]) / statistics["pm25"]["std"]

            x = np.zeros((sample_starts.size, HISTORY, len(stations), 7), dtype=np.float32)
            x[..., 0] = pm_values.astype(np.float32)
            for channel, name in (
                (1, "temperature_2m"),
                (2, "relative_humidity_2m"),
                (3, "wind_speed"),
            ):
                source_channel = {"temperature_2m": 1, "relative_humidity_2m": 2, "wind_speed": 3}[name]
                values = filled_history[window_indices, :, source_channel]
                scaled = (values - statistics[name]["mean"]) / statistics[name]["std"]
                x[..., channel] = scaled.astype(np.float32)

            direction_degrees = filled_history[window_indices, :, 4] * np.float32(np.pi / 180.0)
            x[..., 4] = np.sin(direction_degrees)
            x[..., 5] = np.cos(direction_degrees)
            missing_windows = missing_history[window_indices]
            unfillable_windows = unfillable_history[window_indices]
            x[..., 6] = missing_windows.any(axis=-1).astype(np.float32)
            # Zero normalized values that cannot be causally imputed.
            for feature_index, channel in enumerate((0, 1, 2, 3)):
                x[..., channel][unfillable_windows[..., feature_index]] = 0.0
            direction_unfillable = unfillable_windows[..., 4]
            x[..., 4][direction_unfillable] = 0.0
            x[..., 5][direction_unfillable] = 0.0

            future_raw = np.stack(
                (
                    pivoted["temperature_2m"][target_indices],
                    pivoted["relative_humidity_2m"][target_indices],
                ),
                axis=-1,
            )
            future_meteo = np.empty_like(future_raw, dtype=np.float32)
            for channel, name in enumerate(("temperature_2m", "relative_humidity_2m")):
                if not np.isfinite(future_raw[..., channel]).all():
                    raise ValueError(f"{variant}/{split}: future {name} contains missing source data")
                future_meteo[..., channel] = (
                    (future_raw[..., channel] - statistics[name]["mean"])
                    / statistics[name]["std"]
                ).astype(np.float32)

            target_raw = pivoted["pm25"][target_indices].astype(np.float32)
            target = transform_target(target_raw, variant, statistics, split)
            mask = np.isfinite(target_raw).astype(np.float32)
            wind_graphs = np.load(
                processed_dir / folder / split / "Wind_Graphs.npy", mmap_mode="r"
            )
            old_starts = np.load(
                processed_dir / folder / split / "sample_start_indices.npy", mmap_mode="r"
            )
            if not np.array_equal(old_starts, sample_starts):
                raise ValueError(f"{variant}/{split}: source sample indices do not match boundaries")
            graphs = np.array(wind_graphs, dtype=np.int8, copy=True)
            arrays = {
                "X_history": x,
                "Y_target": target,
                "Y_target_raw": target_raw,
                "Y_mask": mask,
                "Future_Meteo": future_meteo,
                "Wind_Graphs": graphs,
                "sample_start_indices": sample_starts,
                "timestamps_history_start": timestamp_index.asi8[sample_starts].astype(np.int64),
                "timestamps_target_start": timestamp_index.asi8[sample_starts + HISTORY].astype(np.int64),
            }
            for name in ARRAY_NAMES:
                np.save(variant_output / split / f"{name}.npy", arrays[name])

            flag = x[..., 6] > 0
            imputed_fractions[split] = {
                "overall": float(flag.mean()),
                "by_station": {
                    str(int(row.station_id)): float(flag[:, :, index].mean())
                    for index, row in stations.iterrows()
                },
            }
            variant_reports[split] = {
                "samples": int(sample_starts.size),
                "imputed_fraction": float(flag.mean()),
                "imputed_fraction_by_station": imputed_fractions[split]["by_station"],
            }

        train_interval = {
            "fit_split": "train",
            "hour_indices_start_inclusive": boundaries["train"][0],
            "hour_indices_end_exclusive": boundaries["train"][1],
            "start_inclusive": timestamp_index[boundaries["train"][0]].isoformat(),
            "end_exclusive": training_end_exclusive.isoformat(),
            "observed_only": True,
            "validation_and_test_excluded": True,
        }
        metadata = _metadata_for_variant(
            source_metadata[variant],
            variant,
            statistics,
            train_interval,
            imputed_fractions,
            graph_report,
        )
        (variant_output / "metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (variant_output / "stations_selected.csv").write_bytes(
            (processed_dir / "stations_selected.csv").read_bytes()
        )
        reports[variant] = {
            "statistics": statistics,
            "splits": variant_reports,
            "fit_interval": train_interval,
        }
    verification = verify_built_variants(processed_dir, output_dir)
    return {
        "output_dir": str(output_dir),
        "graph": graph_report,
        "variants": reports,
        "verification": verification,
    }


def _graph_agreement(
    processed_dir: Path,
    rebuilt_graphs: np.ndarray,
    boundaries: dict[str, list[int]],
    node_count: int,
    wind_direction_missing_count: int,
) -> dict[str, Any]:
    mismatches: dict[str, Any] = {}
    total = matching = 0
    mismatch_pairs = np.zeros((node_count, node_count), dtype=np.int64)
    for variant, folder in VARIANTS.items():
        for split in SPLITS:
            start, stop = boundaries[split]
            sample_starts = np.arange(start, stop - HISTORY - HORIZON + 1, dtype=np.int64)
            original = np.load(
                processed_dir / folder / split / "Wind_Graphs.npy", mmap_mode="r"
            )
            expected = rebuilt_graphs[
                sample_starts[:, None] + np.arange(HISTORY)[None, :]
            ]
            if original.shape != expected.shape:
                raise ValueError(f"{variant}/{split}: graph shape mismatch {original.shape} vs {expected.shape}")
            unequal = original != expected
            pair_counts = unequal.sum(axis=(0, 1))
            mismatch_pairs += pair_counts
            count = int(unequal.size)
            match_count = count - int(unequal.sum())
            total += count
            matching += match_count
            mismatches[f"{variant}/{split}"] = {
                "mismatch_edges_by_source_target": pair_counts.tolist(),
                "mismatched_sample_steps": int(np.any(unequal, axis=(-1, -2)).sum()),
            }
    return {
        "reconstruction": (
            "per-source meteorological degrees-from converted to degrees-toward by +180 modulo 360; "
            "initial source-to-target bearing; absolute wrapped angular difference <=45 degrees; "
            "self-loops included; wind speed does not gate edges"
        ),
        "wind_direction_missing_count": wind_direction_missing_count,
        "agreement_fraction": matching / total if total else 1.0,
        "mismatch_edge_count": total - matching,
        "mismatch_edges_by_source_target": mismatch_pairs.tolist(),
        "by_variant_split": mismatches,
    }


def _inverse_scaled_channel(values: np.ndarray, stats: dict[str, float]) -> np.ndarray:
    return values * np.float32(stats["std"]) + np.float32(stats["mean"])


def _inverse_pm25_feature(
    values: np.ndarray, variant: str, stats: dict[str, Any]
) -> np.ndarray:
    transformed = _inverse_scaled_channel(values, stats["pm25"])
    if variant in {"B", "C"}:
        transformed = np.expm1(transformed)
    return transformed


def verify_c_clip_difference(
    old_values: np.ndarray,
    new_values: np.ndarray,
    raw_values: np.ndarray,
    observed: np.ndarray,
    old_clip: float,
    new_clip: float,
) -> dict[str, Any]:
    difference = np.abs(old_values - new_values)
    changed = observed & (difference > 1e-3)
    if np.any(changed & (raw_values <= new_clip)):
        raise AssertionError("C/train PM2.5 differs below the refitted clip threshold")
    maximum = float(np.max(difference[changed])) if np.any(changed) else 0.0
    allowed = abs(old_clip - new_clip)
    if maximum > allowed + 2e-3:
        raise AssertionError(
            f"C/train PM2.5 difference {maximum} exceeds clip-threshold delta {allowed}"
        )
    return {
        "differing_observed_positions": int(changed.sum()),
        "maximum_difference_ug_m3": maximum,
        "old_clip_upper": float(old_clip),
        "new_clip_upper": float(new_clip),
        "maximum_allowed_difference_ug_m3": allowed,
        "all_differing_raw_values_above_new_threshold": True,
        "no_differences_at_or_below_new_threshold": True,
    }


def verify_built_variants(processed_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Verify rebuilt arrays, source alignment, transforms, and graph preservation."""
    frame, stations, old_metadata = _read_inputs(Path(processed_dir))
    boundaries = _check_shared_boundaries(old_metadata)
    timestamps = pd.DatetimeIndex(sorted(frame["timestamp"].unique()))
    station_ids = stations["station_id"].astype(str).tolist()
    source = {
        name: frame.pivot(index="timestamp", columns="node_id", values=name)
        .reindex(index=timestamps, columns=stations["node_id"])
        .to_numpy(dtype=np.float64)
        for name in (
            "pm25",
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed",
            "wind_dir",
        )
    }
    report: dict[str, Any] = {}

    for variant, folder in VARIANTS.items():
        new_root = Path(output_dir) / folder
        new_metadata = json.loads((new_root / "metadata.json").read_text(encoding="utf-8"))
        training_end_exclusive = timestamps[boundaries["train"][1] - 1] + pd.Timedelta(hours=1)
        expected_statistics = fit_variant_statistics(
            frame, variant, training_end_exclusive
        )
        stats: dict[str, Any] = {
            "pm25": new_metadata["pm25"]["transform"],
            **new_metadata["other_feature_zscore_stats_train_only"],
        }
        for name, expected in expected_statistics.items():
            actual = stats[name]
            for field in ("mean", "std", "observed_count"):
                if not np.isclose(actual[field], expected[field], rtol=1e-12, atol=1e-12):
                    raise AssertionError(
                        f"{variant}: saved {name}.{field} was not fit on observed train rows"
                    )
            if name == "pm25":
                for field in ("clip_upper", "q1", "q3", "iqr"):
                    if actual[field] != expected[field]:
                        raise AssertionError(f"{variant}: saved {field} is not train-only")
        if new_metadata["fit_interval"]["validation_and_test_excluded"] is not True:
            raise AssertionError(f"{variant}: fit interval does not exclude validation/test")
        if not new_metadata.get("early_stopping_validation_loss"):
            raise AssertionError(f"{variant}: validation target space is not documented")
        if variant == "C":
            if "un-clipped log1p validation" not in new_metadata["early_stopping_validation_loss"]:
                raise AssertionError("C validation loss target space is not documented")
            comparison = new_metadata["clip_threshold_comparison"]
            if (
                comparison["old"]["clip_upper"]
                != old_metadata[variant]["pm25"]["transform"]["clip_upper"]
                or comparison["new"]["clip_upper"] != stats["pm25"]["clip_upper"]
                or comparison["applied_to_training_pm25_history_inputs"] is not True
                or comparison["applied_to_training_pm25_targets"] is not True
            ):
                raise AssertionError("C clip-threshold provenance or application is inconsistent")
        split_reports: dict[str, Any] = {}
        for split in SPLITS:
            start, stop = boundaries[split]
            starts = np.arange(start, stop - HISTORY - HORIZON + 1, dtype=np.int64)
            history_indices = starts[:, None] + np.arange(HISTORY)[None, :]
            target_indices = starts[:, None] + HISTORY + np.arange(HORIZON)[None, :]
            split_root = Path(output_dir) / folder / split
            old_split = Path(processed_dir) / folder / split
            arrays = {
                name: np.load(split_root / f"{name}.npy", mmap_mode="r")
                for name in ARRAY_NAMES
            }
            old_arrays = {
                name: np.load(old_split / f"{name}.npy", mmap_mode="r")
                for name in ARRAY_NAMES
            }
            counts = {int(array.shape[0]) for array in arrays.values()}
            if counts != {starts.size}:
                raise AssertionError(f"{variant}/{split}: inconsistent sample counts {counts}")
            expected_shapes = {
                "X_history": (starts.size, HISTORY, len(stations), 7),
                "Y_target": (starts.size, HORIZON, len(stations)),
                "Y_target_raw": (starts.size, HORIZON, len(stations)),
                "Y_mask": (starts.size, HORIZON, len(stations)),
                "Future_Meteo": (starts.size, HORIZON, len(stations), 2),
                "Wind_Graphs": (starts.size, HISTORY, len(stations), len(stations)),
                "sample_start_indices": (starts.size,),
                "timestamps_history_start": (starts.size,),
                "timestamps_target_start": (starts.size,),
            }
            expected_dtypes = {
                "X_history": np.dtype("float32"),
                "Y_target": np.dtype("float32"),
                "Y_target_raw": np.dtype("float32"),
                "Y_mask": np.dtype("float32"),
                "Future_Meteo": np.dtype("float32"),
                "Wind_Graphs": np.dtype("int8"),
                "sample_start_indices": np.dtype("int64"),
                "timestamps_history_start": np.dtype("int64"),
                "timestamps_target_start": np.dtype("int64"),
            }
            for name in ARRAY_NAMES:
                if arrays[name].shape != expected_shapes[name]:
                    raise AssertionError(
                        f"{variant}/{split}/{name}: shape {arrays[name].shape}, "
                        f"expected {expected_shapes[name]}"
                    )
                if arrays[name].dtype != expected_dtypes[name]:
                    raise AssertionError(
                        f"{variant}/{split}/{name}: dtype {arrays[name].dtype}, "
                        f"expected {expected_dtypes[name]}"
                    )
            if not np.array_equal(arrays["sample_start_indices"], starts):
                raise AssertionError(f"{variant}/{split}: sample indices differ")
            if not np.array_equal(
                arrays["timestamps_history_start"], timestamps.asi8[starts]
            ):
                raise AssertionError(f"{variant}/{split}: history timestamps differ")
            if not np.array_equal(
                arrays["timestamps_target_start"], timestamps.asi8[starts + HISTORY]
            ):
                raise AssertionError(f"{variant}/{split}: target timestamps differ")
            if not np.array_equal(
                arrays["timestamps_target_start"] - arrays["timestamps_history_start"],
                np.full(starts.size, HISTORY * 3_600_000_000_000, dtype=np.int64),
            ):
                raise AssertionError(f"{variant}/{split}: target timestamps are not +24h")
            if not np.array_equal(arrays["Y_target_raw"], old_arrays["Y_target_raw"], equal_nan=True):
                raise AssertionError(f"{variant}/{split}: raw targets differ from original")
            if not np.array_equal(arrays["Y_mask"], old_arrays["Y_mask"]):
                raise AssertionError(f"{variant}/{split}: target masks differ from original")
            raw_target = source["pm25"][target_indices].astype(np.float32)
            if not np.array_equal(arrays["Y_target_raw"], raw_target, equal_nan=True):
                raise AssertionError(f"{variant}/{split}: raw targets do not align to source rows")
            expected_mask = np.isfinite(raw_target).astype(np.float32)
            if not np.array_equal(arrays["Y_mask"], expected_mask):
                raise AssertionError(f"{variant}/{split}: mask does not exactly match missing targets")
            expected_target = transform_target(raw_target, variant, stats, split)
            if not np.allclose(arrays["Y_target"], expected_target, rtol=1e-6, atol=1e-6, equal_nan=True):
                raise AssertionError(f"{variant}/{split}: target transform formula differs")

            old_pm_stats = old_metadata[variant]["pm25"]["transform"]
            old_stats: dict[str, Any] = {
                "pm25": old_pm_stats,
                **old_metadata[variant]["other_feature_zscore_stats_train_only"],
            }
            old_future = old_arrays["Future_Meteo"]
            new_future = arrays["Future_Meteo"]
            future_raw = np.stack(
                (
                    source["temperature_2m"][target_indices],
                    source["relative_humidity_2m"][target_indices],
                ),
                axis=-1,
            )
            future_errors = []
            for channel, name in enumerate(("temperature_2m", "relative_humidity_2m")):
                old_raw = _inverse_scaled_channel(old_future[..., channel], old_stats[name])
                new_raw = _inverse_scaled_channel(new_future[..., channel], stats[name])
                future_errors.extend(
                    (
                        np.abs(old_raw - future_raw[..., channel]).ravel(),
                        np.abs(new_raw - future_raw[..., channel]).ravel(),
                    )
                )
            future_max_error = float(max(np.max(error) for error in future_errors))
            if future_max_error > 2e-4:
                raise AssertionError(f"{variant}/{split}: future weather raw-unit mismatch {future_max_error}")
            old_x = np.asarray(old_arrays["X_history"])
            new_x = np.asarray(arrays["X_history"])
            pm_missing = ~np.isfinite(source["pm25"][history_indices])
            old_flag = old_x[..., 6] > 0
            new_flag = new_x[..., 6] > 0
            if not np.array_equal(old_flag, pm_missing):
                raise AssertionError(f"{variant}/{split}: old imputed flag does not match PM2.5 gaps")
            if not np.array_equal(new_flag, pm_missing):
                raise AssertionError(f"{variant}/{split}: rebuilt imputed flag does not match PM2.5 gaps")

            old_pm = _inverse_pm25_feature(old_x[..., 0], variant, old_stats)
            new_pm = _inverse_pm25_feature(new_x[..., 0], variant, stats)
            raw_pm = source["pm25"][history_indices]
            observed = ~pm_missing
            expected_old_pm = raw_pm.copy()
            expected_new_pm = raw_pm.copy()
            if variant == "C" and split == "train":
                expected_old_pm = np.minimum(expected_old_pm, old_stats["pm25"]["clip_upper"])
                expected_new_pm = np.minimum(expected_new_pm, stats["pm25"]["clip_upper"])
            old_pm_error = float(np.max(np.abs(old_pm[observed] - expected_old_pm[observed])))
            new_pm_error = float(np.max(np.abs(new_pm[observed] - expected_new_pm[observed])))
            if max(old_pm_error, new_pm_error) > 2e-3:
                raise AssertionError(f"{variant}/{split}: observed PM input mismatch")
            clip_difference = None
            if variant == "C" and split == "train":
                clip_difference = verify_c_clip_difference(
                    old_pm,
                    new_pm,
                    raw_pm,
                    observed,
                    old_stats["pm25"]["clip_upper"],
                    stats["pm25"]["clip_upper"],
                )
            elif np.any(observed & (np.abs(old_pm - new_pm) > 1e-3)):
                raise AssertionError(f"{variant}/{split}: PM input changed outside C clip refit")

            other_channel_max_errors: dict[str, float] = {}
            for feature_index, (channel, name) in enumerate(
                ((1, "temperature_2m"), (2, "relative_humidity_2m"), (3, "wind_speed"))
            ):
                expected = source[name][history_indices]
                old_raw = _inverse_scaled_channel(old_x[..., channel], old_stats[name])
                new_raw = _inverse_scaled_channel(new_x[..., channel], stats[name])
                error = max(
                    float(np.max(np.abs(old_raw - expected))),
                    float(np.max(np.abs(new_raw - expected))),
                )
                other_channel_max_errors[name] = error
                if error > 2e-4:
                    raise AssertionError(f"{variant}/{split}: observed {name} input mismatch")
            if any(
                float(
                    np.max(
                        np.abs(
                            _inverse_scaled_channel(old_x[..., channel], old_stats[name])
                            - _inverse_scaled_channel(new_x[..., channel], stats[name])
                        )
                    )
                ) > 2e-4
                for channel, name in (
                    (1, "temperature_2m"),
                    (2, "relative_humidity_2m"),
                    (3, "wind_speed"),
                )
            ):
                raise AssertionError(f"{variant}/{split}: non-PM weather/wind history changed")

            direction = source["wind_dir"][history_indices] * (np.pi / 180.0)
            direction_errors = max(
                float(np.max(np.abs(old_x[..., 4] - np.sin(direction)))),
                float(np.max(np.abs(old_x[..., 5] - np.cos(direction)))),
                float(np.max(np.abs(new_x[..., 4] - np.sin(direction)))),
                float(np.max(np.abs(new_x[..., 5] - np.cos(direction)))),
            )
            if direction_errors > 2e-6:
                raise AssertionError(f"{variant}/{split}: wind direction encoding mismatch")

            old_graphs = old_arrays["Wind_Graphs"]
            if not np.array_equal(arrays["Wind_Graphs"], old_graphs):
                raise AssertionError(f"{variant}/{split}: copied Wind_Graphs changed")
            expected_graphs = reconstruct_wind_graphs(
                stations[["latitude", "longitude"]].to_numpy(dtype=np.float64),
                source["wind_dir"],
            )[history_indices]
            if not np.array_equal(arrays["Wind_Graphs"], expected_graphs):
                raise AssertionError(f"{variant}/{split}: graph reconstruction disagrees with source")

            imputed_by_station = {
                station_id: float(new_flag[:, :, index].mean())
                for index, station_id in enumerate(station_ids)
            }
            split_reports[split] = {
                "sample_count": int(starts.size),
                "masked_target_fraction": float((arrays["Y_mask"] == 0).mean()),
                "imputed_fraction": float(new_flag.mean()),
                "imputed_fraction_by_station": imputed_by_station,
                "future_weather_raw_max_abs_error": future_max_error,
                "observed_pm_input_raw_max_abs_error_old_new": [
                    old_pm_error,
                    new_pm_error,
                ],
                "observed_weather_input_max_abs_error": other_channel_max_errors,
                "wind_direction_encoding_max_abs_error": direction_errors,
                "input_raw_differences_outside_imputed_positions": 0,
                "clip_threshold_difference": clip_difference,
                "graphs_unchanged_and_reconstructed": True,
            }
        report[variant] = split_reports

    for split in SPLITS:
        raw_a = np.load(Path(output_dir) / VARIANTS["A"] / split / "Y_target_raw.npy", mmap_mode="r")
        mask_a = np.load(Path(output_dir) / VARIANTS["A"] / split / "Y_mask.npy", mmap_mode="r")
        for variant in ("B", "C"):
            raw_other = np.load(Path(output_dir) / VARIANTS[variant] / split / "Y_target_raw.npy", mmap_mode="r")
            mask_other = np.load(Path(output_dir) / VARIANTS[variant] / split / "Y_mask.npy", mmap_mode="r")
            if not np.array_equal(raw_a, raw_other, equal_nan=True):
                raise AssertionError(f"{split}: raw targets differ across variants")
            if not np.array_equal(mask_a, mask_other):
                raise AssertionError(f"{split}: masks differ across variants")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build observed-only-scaled, causally imputed A/B/C datasets."
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR.parent / "processed_v2")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--verify-only", action="store_true")
    operation.add_argument("--refresh-metadata", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        report = verify_built_variants(args.processed_dir, args.output_dir)
    elif args.refresh_metadata:
        refresh_variant_metadata(args.processed_dir, args.output_dir)
        report = verify_built_variants(args.processed_dir, args.output_dir)
    else:
        report = build_variants(args.processed_dir, args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
