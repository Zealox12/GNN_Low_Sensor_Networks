from __future__ import annotations

import csv
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import (
    DROPOUT,
    GAT_HEADS,
    GAT_HIDDEN,
    GAT_OUT,
    GRU_HIDDEN,
    LSTM_HIDDEN,
    RESULTS_DIR,
    VARIANT_CHANNELS,
    VARIANT_DATA_DIRS,
    VARIANT_STATION_COUNTS,
)
from src.engine.continuous_dataset import (
    ContinuousWindowDataset,
    ModelInputView,
    _station_coordinates,
    compare_d_f_graphs,
    wind_uv_to_graphs,
)
from src.engine.metrics_extra import (
    apply_eval_masks,
    invert_target,
    masked_validation_metrics,
    metric_values,
    spatial_r2_rows,
    spatial_r2_summary,
)
from src.engine.graph_builder import static_distance_adjacency
from src.engine.plotting import (
    plot_validation_horizon_mae,
    plot_validation_station_metrics,
    plot_validation_time_series,
)
from src.engine.target_transforms import (
    load_target_transform,
    target_transform_name,
)
from src.engine.training import (
    fit,
    observed_source_mask,
    persistence_anchor_from_history,
    seed_everything,
)
from src.models.wind_gated_stgnn import WindGatedSTGNN


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HISTORY_HOURS = 24
HORIZON_HOURS = 24
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
PATIENCE = 10
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
HUBER_DELTA = 1.0
MAX_EPOCHS = 60
LOSS_CURVE_COLUMNS = (
    "epoch",
    "train_loss",
    "val_loss",
    "learning_rate",
    "train_forecast_loss",
    "val_forecast_loss",
    "train_weather_loss",
    "val_weather_loss",
    "weather_mode",
)
METRIC_COLUMNS = (
    "variant",
    "ablation",
    "weather_mode",
    "split",
    "source",
    "subset",
    "scope",
    "station_id",
    "horizon_step",
    "month",
    "mae_ug_m3",
    "rmse_ug_m3",
    "r2",
    "count",
)
WEATHER_LABEL = "oracle future weather (ERA5 actuals)"
WEATHER_LSTM_LABEL = "predicted future weather (weather LSTM)"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_state() -> tuple[str, bool | None]:
    try:
        commit_hash = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit_hash = "unknown"
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        dirty: bool | None = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        dirty = None
    return commit_hash or "unknown", dirty


def _phase3_seed_output_dir(
    variant: str,
    seed: int,
    project_root: Path = PROJECT_ROOT,
    ablation: str = "none",
) -> Path:
    result_dir = "phase3_e" if variant.startswith("E_") else "phase3"
    output_variant = (
        f"{variant}_nograph" if ablation == "no_graph" else variant
    )
    return (
        project_root
        / RESULTS_DIR.name
        / result_dir
        / output_variant
        / f"seed_{seed}"
    )


def _station_ids(data_dir: Path, station_count: int = 5) -> list[str]:
    with (data_dir / "stations_selected.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        rows = sorted(csv.DictReader(file), key=lambda row: int(row["node_id"]))
    if len(rows) != station_count:
        raise ValueError(
            f"expected {station_count} stations, found {len(rows)}"
        )
    return [row["station_id"] for row in rows]


def audit_d_f_graph_equivalence() -> dict[str, Any]:
    d_dir = VARIANT_DATA_DIRS["D"]
    f_dir = VARIANT_DATA_DIRS["F"]
    coordinates = _station_coordinates(d_dir)
    split_results: dict[str, dict[str, int | float]] = {}
    for split in ("train", "validation"):
        d_split = d_dir / split
        f_split = f_dir / split
        d_graphs = np.load(d_split / "Wind_Graphs.npy", mmap_mode="r")
        f_uv = np.load(f_split / "Wind_UV.npy", mmap_mode="r")
        d_mask = np.load(d_split / "M_mask.npy", mmap_mode="r")
        f_mask = np.load(f_split / "M_mask.npy", mmap_mode="r")
        d_timestamps = np.load(d_split / "timestamps.npy", mmap_mode="r")
        f_timestamps = np.load(f_split / "timestamps.npy", mmap_mode="r")
        d_features = np.load(d_split / "X_features.npy", mmap_mode="r")
        f_features = np.load(f_split / "X_features.npy", mmap_mode="r")
        if not np.array_equal(d_mask, f_mask):
            raise ValueError(f"D/F {split} masks are not identical")
        if not np.array_equal(d_timestamps, f_timestamps):
            raise ValueError(f"D/F {split} timestamps are not identical")
        if not np.array_equal(d_features, f_features[..., :7]):
            raise ValueError(f"D/F {split} base feature channels are not identical")
        split_results[split] = compare_d_f_graphs(
            d_graphs, f_uv, coordinates
        )
    entries = sum(int(result["entries"]) for result in split_results.values())
    identical = sum(
        int(result["identical_entries"]) for result in split_results.values()
    )
    mismatches = sum(int(result["mismatches"]) for result in split_results.values())
    zero_speed_mismatches = sum(
        int(result["zero_speed_mismatches"])
        for result in split_results.values()
    )
    return {
        "splits": split_results,
        "entries": entries,
        "identical_entries": identical,
        "identical_fraction": float(identical / entries) if entries else 1.0,
        "mismatches": mismatches,
        "zero_speed_mismatches": zero_speed_mismatches,
        "nonzero_speed_mismatches": mismatches - zero_speed_mismatches,
    }


def _audit_graph_arrays(
    graphs: np.ndarray, wind_uv: np.ndarray, rebuilt_graphs: np.ndarray
) -> dict[str, int | float]:
    actual = np.asarray(graphs)
    vectors = np.asarray(wind_uv, dtype=np.float64)
    rebuilt = np.asarray(rebuilt_graphs)
    if actual.ndim != 3 or actual.shape[-1] != actual.shape[-2]:
        raise ValueError(f"Wind_Graphs has unexpected shape {actual.shape}")
    expected_uv_shape = (actual.shape[0], actual.shape[1], 2)
    if vectors.shape != expected_uv_shape:
        raise ValueError(
            f"Wind_UV expected {expected_uv_shape}, got {vectors.shape}"
        )
    if rebuilt.shape != actual.shape:
        raise ValueError(
            f"Rebuilt graph shape {rebuilt.shape} differs from {actual.shape}"
        )
    mismatch = actual != rebuilt
    speed = np.hypot(vectors[..., 0], vectors[..., 1])
    zero_speed_mismatches = int(
        np.count_nonzero(mismatch & (speed == 0)[..., None])
    )
    mismatches = int(mismatch.sum())
    off_diagonal = actual.copy()
    diagonal_indices = np.arange(actual.shape[-1])
    off_diagonal[:, diagonal_indices, diagonal_indices] = 0
    incoming_edges = actual.astype(np.int64).sum(axis=1)
    no_off_diagonal_edges = off_diagonal.sum(axis=(1, 2)) == 0
    hours = int(actual.shape[0])
    return {
        "entries": int(actual.size),
        "identical_entries": int(actual.size - mismatches),
        "identical_fraction": (
            float(1.0 - mismatches / actual.size) if actual.size else 1.0
        ),
        "mismatches": mismatches,
        "zero_speed_mismatches": zero_speed_mismatches,
        "nonzero_speed_mismatches": mismatches - zero_speed_mismatches,
        "mean_incoming_edges_per_station_hour": (
            float(incoming_edges.mean()) if incoming_edges.size else 0.0
        ),
        "hours_with_no_off_diagonal_edges": int(no_off_diagonal_edges.sum()),
        "hours": hours,
        "fraction_hours_with_no_off_diagonal_edges": (
            float(no_off_diagonal_edges.mean()) if hours else 0.0
        ),
    }


def audit_e_graphs(
    variant: str, data_dir: Path | None = None
) -> dict[str, Any]:
    if variant not in {"E_dense", "E_sparse"}:
        raise ValueError(f"E graph audit does not support {variant!r}")
    data_dir = data_dir or VARIANT_DATA_DIRS[variant]
    station_count = VARIANT_STATION_COUNTS[variant]
    coordinates = _station_coordinates(data_dir, station_count)
    split_results: dict[str, dict[str, int | float]] = {}
    for split in ("train", "validation"):
        split_dir = data_dir / split
        graphs = np.load(split_dir / "Wind_Graphs.npy", mmap_mode="r")
        wind_uv = np.load(split_dir / "Wind_UV.npy", mmap_mode="r")
        rebuilt = wind_uv_to_graphs(wind_uv, coordinates)
        split_results[split] = _audit_graph_arrays(graphs, wind_uv, rebuilt)

    entries = sum(int(result["entries"]) for result in split_results.values())
    identical_entries = sum(
        int(result["identical_entries"]) for result in split_results.values()
    )
    mismatches = sum(
        int(result["mismatches"]) for result in split_results.values()
    )
    zero_speed_mismatches = sum(
        int(result["zero_speed_mismatches"])
        for result in split_results.values()
    )
    hours = sum(int(result["hours"]) for result in split_results.values())
    no_edge_hours = sum(
        int(result["hours_with_no_off_diagonal_edges"])
        for result in split_results.values()
    )
    station_hours = sum(
        int(result["hours"]) * station_count
        for result in split_results.values()
    )
    incoming_sum = sum(
        float(result["mean_incoming_edges_per_station_hour"])
        * int(result["hours"])
        * station_count
        for result in split_results.values()
    )
    return {
        "splits": split_results,
        "entries": entries,
        "identical_entries": identical_entries,
        "identical_fraction": (
            float(identical_entries / entries) if entries else 1.0
        ),
        "mismatches": mismatches,
        "zero_speed_mismatches": zero_speed_mismatches,
        "nonzero_speed_mismatches": mismatches - zero_speed_mismatches,
        "mean_incoming_edges_per_station_hour": (
            float(incoming_sum / station_hours) if station_hours else 0.0
        ),
        "hours_with_no_off_diagonal_edges": no_edge_hours,
        "hours": hours,
        "fraction_hours_with_no_off_diagonal_edges": (
            float(no_edge_hours / hours) if hours else 0.0
        ),
    }


def _metric_report(
    target: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
    timestamps: np.ndarray,
    station_ids: list[str],
    yesterday_prediction: np.ndarray,
    yesterday_valid: np.ndarray,
    last_observed_prediction: np.ndarray,
    last_observed_valid: np.ndarray,
) -> dict[str, Any]:
    overall = metric_values(target, prediction, valid)
    shape = target.shape
    timestamp_cells = np.broadcast_to(timestamps[:, :, None], shape).reshape(-1)
    horizon_cells = np.broadcast_to(
        np.arange(1, HORIZON_HOURS + 1)[None, :, None], shape
    ).reshape(-1)
    station_cells = np.broadcast_to(
        np.asarray(station_ids, dtype=str)[None, None, :], shape
    ).reshape(-1)
    spatial_rows = spatial_r2_rows(
        target.reshape(-1),
        prediction.reshape(-1),
        valid.reshape(-1),
        timestamp_cells,
        horizon_cells,
        station_cells,
        minimum_stations=3,
    )
    pair_rows = np.rec.fromarrays(
        (timestamp_cells[valid.reshape(-1)], horizon_cells[valid.reshape(-1)])
    )
    candidate_pairs = int(np.unique(pair_rows).size)
    spatial = spatial_r2_summary(spatial_rows, candidate_pairs)
    station_r2 = [
        metric_values(
            target[:, :, station_index],
            prediction[:, :, station_index],
            valid[:, :, station_index],
        )["r2"]
        for station_index in range(target.shape[2])
    ]
    finite_station_r2 = [
        float(value) for value in station_r2 if np.isfinite(value)
    ]
    baselines = {
        "same_hour_yesterday": {
            **metric_values(target, yesterday_prediction, yesterday_valid),
            "valid_cells": int(yesterday_valid.sum()),
        },
        "model_on_yesterday_observed_subset": {
            **metric_values(target, prediction, yesterday_valid),
            "valid_cells": int(yesterday_valid.sum()),
        },
        "last_observed_persistence": {
            **metric_values(target, last_observed_prediction, last_observed_valid),
            "valid_cells": int(last_observed_valid.sum()),
        },
        "model_on_last_observed_subset": {
            **metric_values(target, prediction, last_observed_valid),
            "valid_cells": int(last_observed_valid.sum()),
        },
    }
    return {
        "valid_cells": int(overall["n"]),
        "mae": float(overall["mae"]),
        "rmse": float(overall["rmse"]),
        "r2": float(overall["r2"]),
        "spatial_r2_median_min_3_stations": float(spatial["median"]),
        "temporal_r2_station_median": (
            float(np.median(finite_station_r2))
            if finite_station_r2
            else float("nan")
        ),
        "nmae": float(overall["nmae"]),
        "baselines": baselines,
    }


def _phase3_metric_rows(
    prediction: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    timestamps: np.ndarray,
    station_ids: list[str],
    yesterday_prediction: np.ndarray,
    yesterday_valid: np.ndarray,
    last_observed_prediction: np.ndarray,
    last_observed_valid: np.ndarray,
    variant: str,
    ablation: str = "none",
    weather_mode: str = WEATHER_LABEL,
) -> list[dict[str, Any]]:
    if target.ndim != 3:
        raise ValueError("Phase 3 metrics require (samples, horizon, stations) arrays")
    expected_shape = target.shape
    for name, values in (
        ("prediction", prediction),
        ("valid", valid),
        ("yesterday_prediction", yesterday_prediction),
        ("yesterday_valid", yesterday_valid),
        ("last_observed_prediction", last_observed_prediction),
        ("last_observed_valid", last_observed_valid),
    ):
        if values.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}")
    if len(station_ids) != target.shape[2]:
        raise ValueError("station_ids length must match the target station dimension")
    if timestamps.shape != target.shape[:2]:
        raise ValueError("timestamps must have shape (samples, horizon)")

    month_values = np.datetime_as_string(
        timestamps.astype("datetime64[ns]").astype("datetime64[M]"), unit="M"
    )
    scopes: list[tuple[str, int | None, int | None, str]] = [
        ("overall", None, None, "")
    ]
    scopes.extend(
        ("station", station_index, None, "")
        for station_index in range(len(station_ids))
    )
    scopes.extend(
        ("horizon", None, step, "")
        for step in range(target.shape[1])
    )
    scopes.extend(
        ("month", None, None, month)
        for month in sorted(set(month_values.ravel().tolist()))
    )

    valid = np.asarray(valid, dtype=bool) & np.isfinite(target)
    yesterday_valid = np.asarray(yesterday_valid, dtype=bool) & valid
    last_observed_valid = np.asarray(last_observed_valid, dtype=bool) & valid
    sources = (
        (
            "model",
            prediction,
            (
                ("all_valid", valid),
                ("yesterday_observed", yesterday_valid),
                ("persistence_available", last_observed_valid),
            ),
        ),
        (
            "same_hour_yesterday",
            yesterday_prediction,
            (("yesterday_observed", yesterday_valid),),
        ),
        (
            "last_observed_persistence",
            last_observed_prediction,
            (("persistence_available", last_observed_valid),),
        ),
    )
    rows: list[dict[str, Any]] = []
    for source, values, subsets in sources:
        source_valid = valid & np.isfinite(values)
        for subset, subset_mask in subsets:
            selected_mask = source_valid & subset_mask
            for scope, station_index, step, scope_month in scopes:
                if scope == "station":
                    assert station_index is not None
                    selected_values = values[:, :, station_index]
                    selected_target = target[:, :, station_index]
                    selected_valid = selected_mask[:, :, station_index]
                    station_id = station_ids[station_index]
                    horizon_step: int | str = ""
                elif scope == "horizon":
                    assert step is not None
                    selected_values = values[:, step, :]
                    selected_target = target[:, step, :]
                    selected_valid = selected_mask[:, step, :]
                    station_id = ""
                    horizon_step = step + 1
                elif scope == "month":
                    selected_values = values
                    selected_target = target
                    selected_valid = selected_mask & (
                        month_values == scope_month
                    )[:, :, None]
                    station_id = ""
                    horizon_step = ""
                else:
                    selected_values = values
                    selected_target = target
                    selected_valid = selected_mask
                    station_id = ""
                    horizon_step = ""
                metrics = metric_values(
                    selected_target, selected_values, selected_valid
                )
                rows.append(
                    {
                        "variant": variant,
                        "ablation": ablation,
                        "weather_mode": weather_mode,
                        "split": "validation",
                        "source": source,
                        "subset": subset,
                        "scope": scope,
                        "station_id": station_id,
                        "horizon_step": horizon_step,
                        "month": scope_month,
                        "mae_ug_m3": metrics["mae"],
                        "rmse_ug_m3": metrics["rmse"],
                        "r2": metrics["r2"],
                        "count": metrics["n"],
                    }
                )
    return rows


def _write_phase3_outputs(
    output_dir: Path,
    history: list[dict[str, Any]],
    best_epoch: int,
    prediction: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    timestamps: np.ndarray,
    station_ids: list[str],
    yesterday_prediction: np.ndarray,
    yesterday_valid: np.ndarray,
    last_observed_prediction: np.ndarray,
    last_observed_valid: np.ndarray,
    variant: str,
    seed: int,
    ablation: str = "none",
    weather_mode: str = WEATHER_LABEL,
) -> tuple[Path, Path, Path]:
    if not history:
        raise ValueError("Cannot write loss curves for empty training history")
    if not 1 <= best_epoch <= max(int(row["epoch"]) for row in history):
        raise ValueError(f"best_epoch {best_epoch} is not present in history")

    loss_csv_path = output_dir / "loss_curves.csv"
    with loss_csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=LOSS_CURVE_COLUMNS)
        writer.writeheader()
        writer.writerows(
            {column: row[column] for column in LOSS_CURVE_COLUMNS}
            for row in history
        )

    loss_png_path = output_dir / "loss_curves.png"
    epochs = [int(row["epoch"]) for row in history]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(epochs, [float(row["train_loss"]) for row in history], label="train")
    axis.plot(
        epochs,
        [float(row["val_loss"]) for row in history],
        label="validation",
    )
    axis.axvline(best_epoch, color="gray", linestyle="--", label="best epoch")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Masked loss (standardized target space)")
    axis.set_title(f"{variant} seed {seed} (validation)")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(loss_png_path, dpi=160)
    plt.close(figure)

    metrics_path = output_dir / "metrics.csv"
    metric_rows = _phase3_metric_rows(
        prediction,
        target,
        valid,
        timestamps,
        station_ids,
        yesterday_prediction,
        yesterday_valid,
        last_observed_prediction,
        last_observed_valid,
        variant,
        ablation,
        weather_mode,
    )
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=METRIC_COLUMNS)
        writer.writeheader()
        writer.writerows(metric_rows)
    return loss_csv_path, loss_png_path, metrics_path


def _write_validation_predictions(
    path: Path,
    prediction: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    timestamps: np.ndarray,
    station_ids: list[str],
    yesterday_prediction: np.ndarray,
    yesterday_valid: np.ndarray,
    last_observed_prediction: np.ndarray,
    last_observed_valid: np.ndarray,
    variant: str,
    ablation: str = "none",
    weather_mode: str = WEATHER_LABEL,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "variant",
                "ablation",
                "weather_mode",
                "split",
                "timestamp_utc",
                "station_id",
                "horizon_step",
                "prediction_ug_m3",
                "target_ug_m3",
                "target_valid",
                "same_hour_yesterday_ug_m3",
                "yesterday_observed",
                "last_observed_persistence_ug_m3",
                "persistence_available",
            ]
        )
        for sample_index in range(prediction.shape[0]):
            for step in range(HORIZON_HOURS):
                timestamp = (
                    np.datetime_as_string(
                        np.datetime64(int(timestamps[sample_index, step]), "ns"),
                        unit="s",
                    )
                    + "Z"
                )
                for station_index, station_id in enumerate(station_ids):
                    observed = bool(valid[sample_index, step, station_index])
                    writer.writerow(
                        [
                            variant,
                            ablation,
                            weather_mode,
                            "validation",
                            timestamp,
                            station_id,
                            step + 1,
                            float(prediction[sample_index, step, station_index]),
                            (
                                float(target[sample_index, step, station_index])
                                if observed
                                else ""
                            ),
                            int(observed),
                            (
                                float(
                                    yesterday_prediction[
                                        sample_index, step, station_index
                                    ]
                                )
                                if yesterday_valid[
                                    sample_index, step, station_index
                                ]
                                else ""
                            ),
                            int(
                                yesterday_valid[
                                    sample_index, step, station_index
                                ]
                            ),
                            (
                                float(
                                    last_observed_prediction[
                                        sample_index, step, station_index
                                    ]
                                )
                                if last_observed_valid[
                                    sample_index, step, station_index
                                ]
                                else ""
                            ),
                            int(
                                last_observed_valid[
                                    sample_index, step, station_index
                                ]
                            ),
                        ]
                    )


def run_phase3(args: Any) -> None:
    variant = args.variant
    graph_mode = getattr(args, "graph_mode", "dynamic")
    meteo_mode = getattr(
        args,
        "meteo_mode",
        "weather_lstm" if getattr(args, "use_weather_lstm", False) else "era5_oracle",
    )
    mask_offline_sources = getattr(args, "mask_offline_sources", False)
    split_clocks = getattr(args, "split_clocks", False)
    num_clock_channels = getattr(args, "num_clock_channels", 4)
    residual_head = getattr(args, "residual_head", False)
    wind_cone = getattr(args, "wind_cone", 45)
    if graph_mode not in {"dynamic", "static", "none"}:
        raise ValueError(f"unsupported graph mode {graph_mode!r}")
    if wind_cone not in {45, 90, 135}:
        raise ValueError(f"unsupported wind cone half-angle {wind_cone!r}")
    if wind_cone != 45 and graph_mode != "dynamic":
        raise ValueError("--wind-cone values other than 45 require --graph-mode dynamic")
    if wind_cone != 45 and variant not in {"D", "F"}:
        raise ValueError("--wind-cone values other than 45 are supported only for D and F")
    if variant in {"A", "B", "C"}:
        from scripts.run_phase2 import run as run_phase2

        run_phase2(args)
        return
    from scripts.run_phase2 import (
        assert_batch0_model_contract,
        experiment_run_tag,
    )

    if variant not in {"D", "F", "E_dense", "E_sparse"}:
        raise ValueError(
            f"Phase 3 runner does not support {variant!r}"
        )
    if graph_mode == "static" and variant not in {"D", "F"}:
        raise ValueError(
            f"static graph mode is supported only for variants A, B, C, D, and F, "
            f"not {variant!r}"
        )
    run_tag = experiment_run_tag(
        graph_mode,
        mask_offline_sources,
        split_clocks,
        residual_head,
        wind_cone=wind_cone,
    )
    ablation = args.ablation
    is_e_variant = variant in {"E_dense", "E_sparse"}
    if ablation != "none" and not (
        is_e_variant and ablation == "no_graph"
    ):
        if not is_e_variant:
            raise ValueError(
                "Phase 3 supports the fixed oracle-weather model only"
            )
        raise ValueError("Only E variants support the no_graph ablation")
    if ablation == "no_graph":
        if args.mode not in {"smoke", "ablation"}:
            raise ValueError(
                "The no_graph ablation requires --mode smoke or --mode ablation"
            )
    elif args.mode not in {"smoke", "main"}:
        raise ValueError("Phase 3 supports only --mode smoke or --mode main")
    if args.seed not in {42, 43, 44}:
        raise ValueError("Phase 3 seeds are fixed to 42, 43, and 44")
    use_weather_lstm = meteo_mode == "weather_lstm"
    if use_weather_lstm and variant not in {"D", "F"}:
        raise ValueError(
            "Phase 3 weather_lstm mode is supported only for variants D and F"
        )
    weather_label = WEATHER_LSTM_LABEL if use_weather_lstm else WEATHER_LABEL
    if args.batch_size != BATCH_SIZE or args.learning_rate != LEARNING_RATE:
        raise ValueError("Phase 3 batch size and learning rate are fixed")
    if args.patience != PATIENCE:
        raise ValueError(f"Phase 3 patience is fixed at {PATIENCE}")
    expected_epochs = 1 if args.mode == "smoke" else MAX_EPOCHS
    epochs = expected_epochs if args.epochs is None else args.epochs
    if epochs != expected_epochs:
        raise ValueError(
            f"Phase 3 {args.mode} mode requires exactly {expected_epochs} epochs"
        )

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; no CPU fallback will be used.")
    data_dir = args.data_dir or VARIANT_DATA_DIRS[variant]
    scaler_stats_path = Path(data_dir) / "scaler_stats.json"
    scaler_stats = (
        json.loads(scaler_stats_path.read_text(encoding="utf-8"))
        if scaler_stats_path.is_file()
        else {}
    )
    if not isinstance(scaler_stats, dict):
        raise ValueError(f"Expected scaler statistics object in {scaler_stats_path}")
    scaler_pm25 = scaler_stats.get("pm25", {})
    if not isinstance(scaler_pm25, dict):
        raise ValueError(f"Expected PM2.5 scaler object in {scaler_stats_path}")
    if isinstance(scaler_pm25, dict) and isinstance(
        scaler_pm25.get("transform"), dict
    ):
        scaler_pm25 = scaler_pm25["transform"]
    metadata_path: Path | None = Path(data_dir) / "metadata.json"
    if not metadata_path.is_file():
        fallback_path = Path(data_dir) / "meta" / "handoff_info.json"
        metadata_path = fallback_path if fallback_path.is_file() else None
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path is not None
        else {}
    )
    if not isinstance(metadata, dict):
        raise ValueError(f"Expected metadata object in {metadata_path}")
    if metadata_path is not None:
        transform_variant, mean, std = load_target_transform(data_dir)
    else:
        transform_variant = str(scaler_stats.get("variant", variant))
        mean_value = scaler_stats.get("mean", scaler_pm25.get("mean"))
        std_value = scaler_stats.get("std", scaler_pm25.get("std"))
        if mean_value is None or std_value is None:
            raise FileNotFoundError(
                f"Target statistics require metadata or scaler values in {data_dir}"
            )
        mean, std = float(mean_value), float(std_value)
    if transform_variant != variant:
        raise ValueError(
            f"requested {variant}, but {data_dir} identifies as {transform_variant}"
        )
    mean = float(scaler_stats.get("mean", scaler_pm25.get("mean", mean)))
    std = float(scaler_stats.get("std", scaler_pm25.get("std", std)))
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError(
            f"Invalid PM2.5 normalization statistics: mean={mean}, std={std}"
        )
    target_transform = (
        scaler_stats.get("target_transform")
        or scaler_pm25.get("target_transform")
        or target_transform_name(variant)
    )
    step_hours = int(metadata.get("step_hours", 1))
    if step_hours < 1:
        raise ValueError(f"step_hours must be positive, got {step_hours}")
    eval_node_mask_path = Path(data_dir) / "eval_node_mask.npy"
    eval_node_mask = (
        np.asarray(np.load(eval_node_mask_path), dtype=bool)
        if eval_node_mask_path.is_file()
        else None
    )
    if variant == "F":
        graph_audit = audit_d_f_graph_equivalence()
        print(
            "D_vs_F_graphs="
            + json.dumps(graph_audit, sort_keys=True)
        )
        if graph_audit["nonzero_speed_mismatches"]:
            raise RuntimeError(
                "F graph reconstruction has unexplained nonzero-wind mismatches; "
                "refusing to proceed."
            )
    elif is_e_variant:
        graph_audit = audit_e_graphs(variant, Path(data_dir))
        print(
            f"{variant}_graph_audit="
            + json.dumps(graph_audit, sort_keys=True)
        )
        if graph_audit["nonzero_speed_mismatches"]:
            raise RuntimeError(
                f"{variant} shipped graphs have unexplained mismatches at "
                "nonzero wind speeds."
            )
    else:
        graph_audit = None

    channel_count = VARIANT_CHANNELS[variant]
    station_count = VARIANT_STATION_COUNTS[variant]
    static_adj_tensor = None
    if graph_mode == "static":
        static_adj_tensor = torch.as_tensor(
            static_distance_adjacency(
                _station_coordinates(Path(data_dir), station_count)
            )
        )
    train_dataset = ContinuousWindowDataset(
        data_dir,
        variant,
        "train",
        channel_count=channel_count,
        station_count=station_count,
        wind_cone_half_angle=(
            None if wind_cone == 45 else float(wind_cone)
        ),
    )
    validation_dataset = ContinuousWindowDataset(
        data_dir,
        variant,
        "validation",
        channel_count=channel_count,
        station_count=station_count,
        wind_cone_half_angle=(
            None if wind_cone == 45 else float(wind_cone)
        ),
    )
    station_train_mean = None
    if residual_head:
        train_mask = np.asarray(train_dataset.mask) > 0
        station_counts = train_mask.sum(axis=0)
        if np.any(station_counts == 0):
            raise ValueError("cannot compute train mean for a station with no targets")
        station_train_mean = torch.as_tensor(
            np.where(train_mask, train_dataset.x_features[..., 0], 0.0).sum(axis=0)
            / station_counts,
            dtype=torch.float32,
        )
    split_counts = {
        "train": {
            "windows": len(train_dataset),
            "valid_cells": train_dataset.valid_cell_count,
            "yesterday_observed_cells": train_dataset.yesterday_valid_cell_count,
            "last_observed_cells": train_dataset.last_observed_valid_cell_count,
        },
        "validation": {
            "windows": len(validation_dataset),
            "valid_cells": validation_dataset.valid_cell_count,
            "yesterday_observed_cells": validation_dataset.yesterday_valid_cell_count,
            "last_observed_cells": validation_dataset.last_observed_valid_cell_count,
        },
    }
    for split, counts in split_counts.items():
        print(
            f"{variant} {split}: windows={counts['windows']} "
            f"valid_cells={counts['valid_cells']} "
            f"yesterday_observed_cells={counts['yesterday_observed_cells']} "
            f"last_observed_cells={counts['last_observed_cells']}"
        )

    commit_hash, dirty_worktree = _git_state()
    output_dir = (
        RESULTS_DIR
        / "phase3"
        / variant
        / run_tag
        / meteo_mode
        / f"seed_{args.seed}"
    )
    if (output_dir / "run_log.json").exists() or (output_dir / "config.json").exists():
        raise FileExistsError(f"Refusing to overwrite Phase 3 run: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_config = {
        "in_features": channel_count,
        "gat_hidden": GAT_HIDDEN,
        "gat_out": GAT_OUT,
        "gat_heads": GAT_HEADS,
        "lstm_hidden": LSTM_HIDDEN,
        "gru_hidden": GRU_HIDDEN,
        "prediction_horizon": HORIZON_HOURS,
        "dropout": DROPOUT,
        "use_graph": True,
        "use_attention": True,
        "use_future_meteo": True,
        "use_weather_lstm": use_weather_lstm,
        "weather_loss_weight": 1.0,
        "graph_mode": graph_mode,
        "mask_offline_sources": mask_offline_sources,
        "split_clocks": split_clocks,
        "num_clock_channels": num_clock_channels,
        "residual_head": residual_head,
        "num_nodes": station_count,
    }
    if graph_mode == "static":
        model_config.update(
            graph_mode="static",
            use_edge_weights=True,
            num_nodes=station_count,
        )
    if ablation == "no_graph":
        model_config["use_graph"] = False
    hyperparameters = {
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "history_hours": HISTORY_HOURS,
        "horizon_hours": HORIZON_HOURS,
        "stride": 1,
        "huber_delta": HUBER_DELTA,
        "max_epochs": epochs,
        "patience": PATIENCE,
        "lr_scheduler": "ReduceLROnPlateau",
        "lr_scheduler_factor": 0.5,
        "lr_scheduler_patience": max(1, PATIENCE // 3),
        "dropout": DROPOUT,
        "gradient_clip": GRAD_CLIP,
        "seeds": [42, 43, 44],
        "gat_layers": 2,
        "gat_heads": GAT_HEADS,
        "gat_hidden": GAT_HIDDEN,
        "gat_out": GAT_OUT,
        "bilstm_hidden_per_direction": LSTM_HIDDEN,
        "gru_hidden": GRU_HIDDEN,
        "future_weather": (
            "weather LSTM predictions" if use_weather_lstm else "oracle ERA5"
        ),
        "loss": "masked Huber",
    }
    config = {
        "variant": variant,
        "data_dir": str(data_dir),
        "meteo_mode": meteo_mode,
        "run_tag": run_tag,
        "graph_mode": graph_mode,
        "seed": args.seed,
        "channel_count": channel_count,
        "station_count": station_count,
        "architecture": model_config,
        "hyperparameters": hyperparameters,
        "target_transform": {
            "formula": "expm1(z * std + mean)",
            "mean": mean,
            "std": std,
            "inverse_clipping": variant not in {
                "D",
                "F",
                "E_dense",
                "E_sparse",
            },
        },
        "window_counts": split_counts,
        "graph_equivalence": graph_audit,
        "git_commit": commit_hash,
        "dirty_worktree": dirty_worktree,
        "output_dir": str(output_dir),
    }
    if is_e_variant:
        config["ablation"] = ablation
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    device = torch.device(args.device)
    seed_everything(args.seed)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        ModelInputView(train_dataset),
        batch_size=BATCH_SIZE,
        shuffle=args.mode != "smoke",
        generator=generator if args.mode != "smoke" else None,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        ModelInputView(validation_dataset),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = WindGatedSTGNN.from_config(model_config)
    assert_batch0_model_contract(
        model,
        next(iter(validation_loader)),
        device,
        static_adj=static_adj_tensor,
        station_train_mean=station_train_mean,
    )
    print(
        f"run={args.mode} variant={variant} device={device} seed={args.seed} "
        + (
            f"ablation={ablation} "
            if ablation != "none"
            else ""
        )
        + f"hyperparameters={json.dumps(hyperparameters, sort_keys=True)}"
    )
    training_started = time.perf_counter()
    history = fit(
        model,
        train_loader,
        validation_loader,
        device,
        epochs=epochs,
        patience=PATIENCE,
        learning_rate=LEARNING_RATE,
        checkpoint_path=output_dir / "best.pt",
        seed=args.seed,
        loss_name="huber",
        last_checkpoint_path=output_dir / "last.pt",
        weight_decay=WEIGHT_DECAY,
        grad_clip=GRAD_CLIP,
        huber_delta=HUBER_DELTA,
        mask_channel_index=6,
        mask_is_missing=True,
        static_adj=static_adj_tensor,
        station_train_mean=station_train_mean,
    )
    training_seconds = time.perf_counter() - training_started
    if not history:
        raise RuntimeError("Training returned no epoch history")
    best_epoch = min(history, key=lambda row: float(row["val_loss"]))["epoch"]
    checkpoint = torch.load(output_dir / "best.pt", map_location="cpu")
    selected_model = WindGatedSTGNN.from_config(checkpoint["model_config"])
    selected_model.load_state_dict(checkpoint["model_state_dict"])
    selected_model.to(device).eval()

    prediction_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    valid_parts: list[np.ndarray] = []
    yesterday_parts: list[np.ndarray] = []
    yesterday_valid_parts: list[np.ndarray] = []
    last_observed_parts: list[np.ndarray] = []
    last_observed_valid_parts: list[np.ndarray] = []
    timestamp_parts: list[np.ndarray] = []
    val_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    with torch.no_grad():
        for batch in val_loader:
            x_device = batch["X_history"].to(device)
            adjacency_device = batch["Wind_Graphs"].to(device)
            future_meteo = batch["Future_Meteo"].to(device)
            model_kwargs: dict[str, torch.Tensor] = {}
            if selected_model.mask_offline_sources:
                model_kwargs["m_hist"] = observed_source_mask(
                    x_device, 6, True
                )
            if selected_model.graph_mode == "static":
                assert static_adj_tensor is not None
                model_kwargs["static_adj"] = static_adj_tensor.to(device)
            if selected_model.residual_head:
                assert station_train_mean is not None
                model_kwargs["persistence_anchor"] = persistence_anchor_from_history(
                    x_device,
                    batch["Y_target"].shape[1],
                    station_train_mean,
                    6,
                    True,
                )
            prediction_z = selected_model(
                x_device,
                adjacency_device,
                None if selected_model.use_weather_lstm else future_meteo,
                **model_kwargs,
            )
            prediction_parts.append(prediction_z.cpu().numpy())
            target_parts.append(batch["Y_target_raw"].numpy())
            valid_parts.append(batch["Y_mask"].numpy() > 0)
            yesterday_parts.append(batch["Y_persistence_raw"].numpy())
            yesterday_valid_parts.append(batch["Persistence_mask"].numpy() > 0)
            last_observed_parts.append(batch["Y_last_observed_raw"].numpy())
            last_observed_valid_parts.append(
                batch["Last_observed_mask"].numpy() > 0
            )
            timestamp_parts.append(batch["target_timestamps"].numpy())
    prediction_raw = invert_target(
        np.concatenate(prediction_parts), mean, std, target_transform
    )
    target_raw = np.concatenate(target_parts)
    valid = apply_eval_masks(
        np.concatenate(valid_parts), eval_node_mask
    ) & np.isfinite(target_raw)
    yesterday_prediction = np.concatenate(yesterday_parts)
    yesterday_valid = np.concatenate(yesterday_valid_parts) & valid
    last_observed_prediction = np.concatenate(last_observed_parts)
    last_observed_valid = np.concatenate(last_observed_valid_parts) & valid
    timestamps = np.concatenate(timestamp_parts)
    station_ids = _station_ids(Path(data_dir), station_count)
    _write_validation_predictions(
        output_dir / "validation_predictions.csv",
        prediction_raw,
        target_raw,
        valid,
        timestamps,
        station_ids,
        yesterday_prediction,
        yesterday_valid,
        last_observed_prediction,
        last_observed_valid,
        variant,
        ablation,
        weather_mode=weather_label,
    )
    validation_metrics = _metric_report(
        target_raw,
        prediction_raw,
        valid,
        timestamps,
        station_ids,
        yesterday_prediction,
        yesterday_valid,
        last_observed_prediction,
        last_observed_valid,
    )
    metrics_json = masked_validation_metrics(
        target_raw, prediction_raw, valid, step_hours
    )
    if variant in {"D", "F"} and eval_node_mask is None:
        valid_cells = metrics_json["valid_cells"]
        if valid_cells != 161835:
            raise ValueError(
                f"{variant} valid_cells={valid_cells}; expected 161835 "
                "when eval_node_mask is not in use"
            )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics_json, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    loss_csv_path, loss_png_path, metrics_path = _write_phase3_outputs(
        output_dir,
        history,
        int(best_epoch),
        prediction_raw,
        target_raw,
        valid,
        timestamps,
        station_ids,
        yesterday_prediction,
        yesterday_valid,
        last_observed_prediction,
        last_observed_valid,
        variant,
        args.seed,
        ablation,
        weather_mode=weather_label,
    )
    print(
        f"validation: MAE={validation_metrics['mae']:.6f} "
        f"RMSE={validation_metrics['rmse']:.6f} "
        f"R2={validation_metrics['r2']:.6f} "
        f"spatial_R2_median_min3="
        f"{validation_metrics['spatial_r2_median_min_3_stations']:.6f} "
        f"temporal_R2_station_median="
        f"{validation_metrics['temporal_r2_station_median']:.6f} "
        f"nMAE={validation_metrics['nmae']:.6f} "
        f"valid_cells={validation_metrics['valid_cells']}"
    )
    for baseline, metrics in validation_metrics["baselines"].items():
        print(
            f"validation_subset={baseline} valid_cells={metrics['valid_cells']} "
            f"MAE={float(metrics['mae']):.6f} "
            f"RMSE={float(metrics['rmse']):.6f} "
            f"R2={float(metrics['r2']):.6f} "
            f"nMAE={float(metrics['nmae']):.6f}"
        )
    config.update(
        {
            "best_epoch": int(checkpoint["epoch"]),
            "best_validation_loss": float(checkpoint["val_loss"]),
            "training_seconds": training_seconds,
            "completed_epochs": len(history),
        }
    )
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    log_commit_hash, git_dirty = _git_state()
    run_log = {
        "timestamp_utc": _utc_now(),
        "git_commit_hash": log_commit_hash,
        "git_dirty": git_dirty,
        "seed": args.seed,
        "split": "val",
        "valid_cells": metrics_json["valid_cells"],
        "hyperparameters": vars(args),
        "validation_metrics": metrics_json,
    }
    (output_dir / "run_log.json").write_text(
        json.dumps(run_log, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    figures_dir = output_dir.parent / "figures"
    plot_validation_station_metrics(
        target_raw, prediction_raw, valid, station_ids, figures_dir, args.seed
    )
    plot_validation_horizon_mae(
        target_raw, prediction_raw, valid, step_hours, figures_dir, args.seed
    )
    plot_validation_time_series(
        target_raw,
        prediction_raw,
        valid,
        timestamps,
        station_ids,
        figures_dir,
        args.seed,
    )
    if all(
        (output_dir.parent / f"seed_{seed}").is_dir()
        for seed in (42, 43, 44)
    ):
        from scripts.aggregate_phase3 import aggregate_three_seed_metrics

        summary_path = aggregate_three_seed_metrics(output_dir.parent)
        if summary_path is not None:
            print(f"seed_summary={summary_path}")
    print(f"loss_curves_csv={loss_csv_path}")
    print(f"loss_curves_png={loss_png_path}")
    print(f"metrics_csv={metrics_path}")
    print(
        f"Variant: {variant} | run_tag: {run_tag} | Meteo: {meteo_mode} "
        f"| Seed: {args.seed} | Masked MAE: {metrics_json['masked_mae']:.6f} "
        f"| Masked RMSE: {metrics_json['masked_rmse']:.6f} | nMAE: "
        f"{metrics_json['nmae']:.6f} | Overall R2: "
        f"{metrics_json['overall_r2']:.6f} | Spatial Median R2: "
        f"{metrics_json['spatial_median_r2']:.6f} | Temporal Median R2: "
        f"{metrics_json['temporal_median_r2']:.6f} | Valid Cells: "
        f"{metrics_json['valid_cells']}"
    )
