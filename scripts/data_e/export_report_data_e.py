from __future__ import annotations

import itertools
import json
import math
import re
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd


DATASETS = ("knowair_cone90", "knowair_cone45")
NEURAL_MODELS = ("none", "static", "dynamic")
BASELINE_MODELS = ("persistence_t1", "persistence_t24", "ridge_ar")
SEEDS = (42, 43, 44)
T_IN = 8
T_OUT = 8
STEP_HOURS = 3
MAX_REPORT_BYTES = 30 * 1024 * 1024
ARTIFACT_NAMES = {
    "metrics.json",
    "history.csv",
    "run_log.json",
    "config.json",
    "run_time.json",
    "chosen_alphas.json",
    "validation_predictions.npy",
}
METRIC_KEYS = (
    "masked_mae",
    "masked_rmse",
    "nmae",
    "smape",
    "ioa",
    "overall_r2",
    "spatial_median_r2",
    "temporal_median_r2",
    "mae_gt35",
    "mae_gtp90",
    "valid_cells",
)


def _log(message: str) -> None:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"[{stamp}] {message}", flush=True)


def _warn(message: str, warnings: list[str]) -> None:
    warnings.append(message)
    _log(f"WARN: {message}")


def _json(path: Path, warnings: list[str], *, required: bool = False) -> dict[str, Any]:
    if not path.is_file():
        if required:
            _warn(f"Missing JSON: {path.relative_to(PROJECT_ROOT)}", warnings)
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        _warn(f"Could not read JSON {path.relative_to(PROJECT_ROOT)}: {error}", warnings)
        return {}
    if not isinstance(value, dict):
        _warn(f"Expected a JSON object in {path.relative_to(PROJECT_ROOT)}", warnings)
        return {}
    return value


def _split_dir(dataset_dir: Path, split: str) -> Path:
    if split == "validation":
        for name in ("validation", "val"):
            candidate = dataset_dir / name
            if candidate.is_dir():
                return candidate
    return dataset_dir / split


def _read_npy(path: Path, warnings: list[str], *, required: bool = True) -> np.ndarray | None:
    if not path.is_file():
        if required:
            _warn(f"Missing array: {path.relative_to(PROJECT_ROOT)}", warnings)
        return None
    try:
        return np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as error:
        _warn(f"Could not load {path.relative_to(PROJECT_ROOT)}: {error}", warnings)
        return None


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _flatten(prefix: str, value: Any, output: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            _flatten(name, child, output)
    elif isinstance(value, list):
        output[prefix] = json.dumps(value, separators=(",", ":"), sort_keys=True)
    else:
        output[prefix] = value


def _write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    columns: list[str] | None = None,
) -> None:
    frame = pd.DataFrame(rows, columns=columns)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.astype(object).where(pd.notna(frame), "")
    frame.to_csv(path, index=False, encoding="utf-8")


def _is_smoke(path: Path) -> bool:
    return any("smoke" in part.lower() for part in path.parts)


def _has_artifact(path: Path) -> bool:
    return any((path / name).is_file() for name in ARTIFACT_NAMES)


def _seed_from_path(path: Path) -> int | None:
    for part in reversed(path.parts):
        match = re.fullmatch(r"seed_(\d+)", part, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def _load_timing_rows(path: Path, warnings: list[str]) -> dict[tuple[str, str, int], dict[str, Any]]:
    if not path.is_file():
        _warn(f"Missing timing index: {path.relative_to(PROJECT_ROOT)}", warnings)
        return {}
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, pd.errors.ParserError, UnicodeError) as error:
        _warn(f"Could not read timing index {path.relative_to(PROJECT_ROOT)}: {error}", warnings)
        return {}
    required = {"dataset", "graph", "seed"}
    if not required.issubset(frame.columns):
        _warn(f"Unexpected columns in {path.relative_to(PROJECT_ROOT)}", warnings)
        return {}
    result: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in frame.to_dict(orient="records"):
        try:
            key = (str(row["dataset"]), str(row["graph"]), int(row["seed"]))
        except (TypeError, ValueError):
            continue
        result[key] = row
    return result


def _discover_runs(
    results_root: Path,
    timing_rows: dict[tuple[str, str, int], dict[str, Any]],
    warnings: list[str],
) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for model in (*NEURAL_MODELS, *BASELINE_MODELS):
            model_dir = results_root / dataset / model
            if not model_dir.is_dir():
                continue
            candidates = [model_dir] if not _is_smoke(model_dir) and _has_artifact(model_dir) else []
            for path in model_dir.rglob("*"):
                if (
                    path.is_dir()
                    and not _is_smoke(path)
                    and (
                        _has_artifact(path)
                        or (model in NEURAL_MODELS and _seed_from_path(path) is not None)
                        or (
                            model in BASELINE_MODELS
                            and path == model_dir / "bundled"
                            and not any(child.is_dir() for child in path.iterdir())
                        )
                    )
                    and (model not in NEURAL_MODELS or _seed_from_path(path) is not None)
                ):
                    candidates.append(path)
            for run_dir in sorted(set(candidates)):
                seed = _seed_from_path(run_dir) if model in NEURAL_MODELS else None
                run_log = _json(run_dir / "run_log.json", warnings)
                config = _json(run_dir / "config.json", warnings)
                run_time = _json(run_dir / "run_time.json", warnings)
                metrics_path = run_dir / "metrics.json"
                history_path = run_dir / "history.csv"
                prediction_path = run_dir / "validation_predictions.npy"
                timing = None
                if seed is not None:
                    timing = timing_rows.get((dataset, model, seed))
                has_metrics = metrics_path.is_file()
                has_history = history_path.is_file()
                has_prediction = prediction_path.is_file()
                has_run_time = (
                    (run_dir / "run_time.json").is_file()
                    or _finite_float(run_log.get("wall_clock_seconds")) is not None
                    or timing is not None
                )
                if model in NEURAL_MODELS:
                    complete = (
                        has_metrics
                        and has_history
                        and (run_dir / "config.json").is_file()
                        and (run_dir / "run_log.json").is_file()
                    )
                else:
                    complete = (
                        has_metrics
                        and (run_dir / "run_time.json").is_file()
                        and (
                            model != "ridge_ar"
                            or (run_dir / "chosen_alphas.json").is_file()
                        )
                    )
                if not has_metrics:
                    _warn(f"Missing metrics.json: {run_dir.relative_to(PROJECT_ROOT)}", warnings)
                if model in NEURAL_MODELS and not has_history:
                    _warn(f"Missing history.csv: {run_dir.relative_to(PROJECT_ROOT)}", warnings)
                if model in NEURAL_MODELS:
                    for filename in ("config.json", "run_log.json"):
                        if not (run_dir / filename).is_file():
                            _warn(f"Missing {filename}: {run_dir.relative_to(PROJECT_ROOT)}", warnings)
                if model in BASELINE_MODELS and not (run_dir / "run_time.json").is_file():
                    _warn(f"Missing run_time.json: {run_dir.relative_to(PROJECT_ROOT)}", warnings)
                if not has_run_time:
                    _warn(f"Runtime unavailable: {run_dir.relative_to(PROJECT_ROOT)}", warnings)
                if (
                    not has_prediction
                    and model not in ("persistence_t1", "persistence_t24")
                ):
                    _warn(
                        f"Predictions unavailable; derived prediction tables will skip "
                        f"{run_dir.relative_to(PROJECT_ROOT)}",
                        warnings,
                    )
                if model == "ridge_ar" and not (run_dir / "chosen_alphas.json").is_file():
                    _warn(f"Missing chosen_alphas.json: {run_dir.relative_to(PROJECT_ROOT)}", warnings)

                cone = "90" if dataset.endswith("cone90") else "45"
                runs.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "cone": cone,
                        "seed": seed,
                        "path": str(run_dir.relative_to(results_root)),
                        "run_dir": run_dir,
                        "metrics": _json(metrics_path, warnings),
                        "config": config,
                        "run_log": run_log,
                        "run_time": run_time,
                        "timing": timing,
                        "history_path": history_path,
                        "prediction_path": prediction_path,
                        "has_metrics_json": has_metrics,
                        "has_history_csv": has_history,
                        "has_run_time": has_run_time,
                        "has_predictions": has_prediction,
                        "status": "complete" if complete else "incomplete",
                    }
                )

    found = {
        (run["dataset"], run["model"], run["seed"])
        for run in runs
    }
    for dataset in DATASETS:
        expected_models = (
            ("none", "static", "dynamic")
            if dataset == "knowair_cone90"
            else ("dynamic",)
        )
        for model in expected_models:
            seeds = {
                run["seed"]
                for run in runs
                if run["dataset"] == dataset and run["model"] == model
            }
            if len(seeds) != 3 or set(seeds) != set(SEEDS):
                _warn(
                    f"{dataset}/{model}: expected seeds {SEEDS}, found {sorted(seeds, key=str)}",
                    warnings,
                )
            for seed in SEEDS:
                if (dataset, model, seed) not in found:
                    _warn(f"Missing expected run directory: {dataset}/{model}/seed_{seed}", warnings)
        for model in BASELINE_MODELS:
            if not any(run["dataset"] == dataset and run["model"] == model for run in runs):
                _warn(f"Missing deterministic baseline run: {dataset}/{model}", warnings)

    duplicate_keys: dict[tuple[Any, ...], str] = {}
    for run in runs:
        key = (run["dataset"], run["model"], run["seed"])
        if key in duplicate_keys:
            _warn(
                f"Duplicate run key {key}: {duplicate_keys[key]} and {run['path']}",
                warnings,
            )
        else:
            duplicate_keys[key] = run["path"]
    return runs


def _load_dataset(dataset: str, built_root: Path, stations_path: Path, warnings: list[str]) -> dict[str, Any]:
    dataset_dir = built_root / dataset
    metadata = _json(dataset_dir / "metadata.json", warnings, required=True)
    scaler = _json(dataset_dir / "scaler_stats.json", warnings, required=True)
    build_report = _json(dataset_dir / "build_report.json", warnings, required=True)
    static_adj = _read_npy(dataset_dir / "static_adj.npy", warnings)
    eval_node_mask = _read_npy(dataset_dir / "eval_node_mask.npy", warnings)

    splits: dict[str, dict[str, Any]] = {}
    for split in ("train", "validation"):
        split_dir = _split_dir(dataset_dir, split)
        arrays = {
            "PM25_raw": _read_npy(split_dir / "PM25_raw.npy", warnings),
            "Y_mask": _read_npy(split_dir / "Y_mask.npy", warnings),
            "timestamps": _read_npy(split_dir / "timestamps.npy", warnings),
            "sample_start_indices": _read_npy(
                split_dir / "sample_start_indices.npy", warnings
            ),
        }
        if split == "validation":
            arrays["Wind_Graphs"] = _read_npy(
                split_dir / "Wind_Graphs.npy", warnings
            )
        splits[split] = arrays

    if not stations_path.is_file():
        _warn(f"Missing station metadata: {stations_path.relative_to(PROJECT_ROOT)}", warnings)
        stations = pd.DataFrame(
            {
                "node_idx": np.arange(int(metadata.get("N", 0))),
                "city_id": "",
                "city_name": "",
                "latitude": np.nan,
                "longitude": np.nan,
            }
        )
    else:
        try:
            stations = pd.read_csv(stations_path, encoding="utf-8-sig")
        except (OSError, pd.errors.ParserError, UnicodeError) as error:
            _warn(f"Could not read stations file: {error}", warnings)
            stations = pd.DataFrame()
    if not stations.empty and "node_idx" in stations.columns:
        stations = stations.sort_values("node_idx").reset_index(drop=True)

    for split, data in splits.items():
        raw = data["PM25_raw"]
        mask = data["Y_mask"]
        starts = data["sample_start_indices"]
        times = data["timestamps"]
        if raw is not None and mask is not None and raw.shape != mask.shape:
            _warn(f"{dataset}/{split}: PM25_raw/Y_mask shape mismatch", warnings)
        if starts is not None:
            expected_windows = metadata.get("window_counts", {}).get(split)
            if expected_windows is not None and len(starts) != int(expected_windows):
                _warn(
                    f"{dataset}/{split}: metadata window count {expected_windows} "
                    f"!= sample_start_indices length {len(starts)}",
                    warnings,
                )
        if times is not None and raw is not None and len(times) != raw.shape[0]:
            _warn(f"{dataset}/{split}: timestamps length differs from PM25_raw", warnings)

    return {
        "dataset": dataset,
        "dataset_dir": dataset_dir,
        "metadata": metadata,
        "scaler": scaler,
        "build_report": build_report,
        "static_adj": static_adj,
        "eval_node_mask": eval_node_mask,
        "splits": splits,
        "stations": stations,
    }


def _split_valid_values(data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    raw = data.get("PM25_raw")
    mask = data.get("Y_mask")
    if raw is None or mask is None:
        return np.empty((0, 0), dtype=np.float64), np.zeros((0, 0), dtype=bool)
    values = np.asarray(raw, dtype=np.float64)
    valid = (np.asarray(mask) > 0) & np.isfinite(values)
    return values, valid


def _datetime_range(timestamps: np.ndarray | None) -> tuple[str, str]:
    if timestamps is None or len(timestamps) == 0:
        return "", ""
    dates = pd.to_datetime(np.asarray(timestamps), utc=True, errors="coerce")
    dates = dates[~pd.isna(dates)]
    if len(dates) == 0:
        return "", ""
    return dates.min().isoformat(), dates.max().isoformat()


def _build_dataset_info(bundles: dict[str, dict[str, Any]], warnings: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset, bundle in bundles.items():
        metadata = bundle["metadata"]
        scaler = bundle["scaler"]
        sizes = metadata.get("split_sizes", {})
        windows = metadata.get("window_counts", {})
        row: dict[str, Any] = {
            "dataset": dataset,
            "N_cities": metadata.get("N", ""),
            "X_channels": metadata.get("in_channels", ""),
            "F_meteo_channels": metadata.get("meteo_dim", ""),
            "step_hours": metadata.get("step_hours", ""),
            "T_in": metadata.get("T_in", ""),
            "T_out": metadata.get("T_out", ""),
            "expected_val_cells": metadata.get("expected_val_cells", ""),
            "target_transform": metadata.get("target_transform", ""),
            "none_steps_excluded": metadata.get("none_steps_excluded", ""),
        }
        for split in ("train", "validation", "test", "none"):
            key = "validation" if split == "val" else split
            row[f"{split}_steps"] = sizes.get(key, 0 if split == "none" and metadata.get("none_steps_excluded") else "")
            row[f"{split}_windows"] = windows.get(key, 0 if split == "none" else "")
            if split in {"train", "validation"}:
                data = bundle["splits"][split]
                start, end = _datetime_range(data.get("timestamps"))
                label = "val" if split == "validation" else split
                row[f"{label}_start_utc"] = start
                row[f"{label}_end_utc"] = end
                values, valid = _split_valid_values(data)
                selected = values[valid]
                row[f"pm25_{label}_n"] = int(selected.size)
                for statistic in ("mean", "std", "min", "max"):
                    row[f"pm25_{label}_{statistic}"] = (
                        float(getattr(np, statistic)(selected))
                        if selected.size
                        else ""
                    )
            elif split == "test":
                row["test_start_utc"] = ""
                row["test_end_utc"] = ""
                row["pm25_test_n"] = ""
                for statistic in ("mean", "std", "min", "max"):
                    row[f"pm25_test_{statistic}"] = ""

        validation = bundle["splits"]["validation"]
        values, valid = _split_valid_values(validation)
        selected = values[valid]
        if selected.size:
            for percentile in (50, 75, 90, 95, 99):
                row[f"pm25_val_p{percentile}"] = float(
                    np.percentile(selected, percentile)
                )
            for threshold in (35, 75, 150):
                row[f"pm25_val_fraction_gt_{threshold}"] = float(
                    np.mean(selected > threshold)
                )
        else:
            for percentile in (50, 75, 90, 95, 99):
                row[f"pm25_val_p{percentile}"] = ""
            for threshold in (35, 75, 150):
                row[f"pm25_val_fraction_gt_{threshold}"] = ""

        per_channel = scaler.get("per_channel", {})
        for channel in range(int(metadata.get("in_channels", 18))):
            stats = per_channel.get(str(channel), {})
            row[f"scaler_channel_{channel}_mean"] = stats.get("mean", "")
            row[f"scaler_channel_{channel}_std"] = stats.get("std", "")
        row["pm25_scaler_mean"] = scaler.get("mean", "")
        row["pm25_scaler_std"] = scaler.get("std", "")
        row["static_sigma_km"] = bundle["build_report"].get("static_sigma_km", "")
        rows.append(row)
    _warn(
        "Test-split arrays and timestamps were not opened; test date ranges and "
        "PM2.5 distributions are intentionally blank in dataset_info.csv.",
        warnings,
    )
    return rows


def _graph_summary(graphs: np.ndarray, node_count: int) -> dict[str, Any]:
    edge_counts: list[np.ndarray] = []
    out_total = np.zeros(node_count, dtype=np.float64)
    in_total = np.zeros(node_count, dtype=np.float64)
    step_count = int(graphs.shape[0])
    for start in range(0, step_count, 128):
        chunk = np.asarray(graphs[start : start + 128])
        diagonal = np.diagonal(chunk, axis1=1, axis2=2).astype(np.int64)
        edges = chunk.sum(axis=(1, 2), dtype=np.int64) - diagonal.sum(axis=1)
        edge_counts.append(edges)
        out_total += (chunk.sum(axis=2, dtype=np.float64) - diagonal).sum(axis=0)
        in_total += (chunk.sum(axis=1, dtype=np.float64) - diagonal).sum(axis=0)
    all_edges = np.concatenate(edge_counts) if edge_counts else np.zeros(0)
    possible = node_count * max(node_count - 1, 0)
    return {
        "mean_nonself_edges": float(all_edges.mean()) if all_edges.size else "",
        "min_nonself_edges": int(all_edges.min()) if all_edges.size else "",
        "max_nonself_edges": int(all_edges.max()) if all_edges.size else "",
        "mean_out_degree": float(out_total.sum() / (step_count * node_count)) if step_count and node_count else "",
        "mean_in_degree": float(in_total.sum() / (step_count * node_count)) if step_count and node_count else "",
        "fraction_possible_edges": float(all_edges.mean() / possible) if all_edges.size and possible else "",
        "city_out_degree": out_total / step_count if step_count else np.zeros(node_count),
        "city_in_degree": in_total / step_count if step_count else np.zeros(node_count),
        "mean_edges_per_step": float(all_edges.mean()) if all_edges.size else 0.0,
    }


def _haversine_matrix(stations: pd.DataFrame) -> np.ndarray:
    lat = np.radians(pd.to_numeric(stations["latitude"], errors="coerce").to_numpy(dtype=np.float64))
    lon = np.radians(pd.to_numeric(stations["longitude"], errors="coerce").to_numpy(dtype=np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2.0) ** 2
    )
    return 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _build_graph_tables(
    bundles: dict[str, dict[str, Any]],
    warnings: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    graph_summaries: dict[str, dict[str, Any]] = {}
    station_values: dict[str, dict[str, Any]] = {}
    for dataset, bundle in bundles.items():
        meta = bundle["metadata"]
        node_count = int(meta.get("N", 0))
        graph = bundle["splits"]["validation"].get("Wind_Graphs")
        if graph is None:
            _warn(f"{dataset}: validation Wind_Graphs unavailable", warnings)
            continue
        if graph.ndim != 3 or graph.shape[1:] != (node_count, node_count):
            _warn(f"{dataset}: unexpected validation Wind_Graphs shape {graph.shape}", warnings)
            continue
        summary = _graph_summary(graph, node_count)
        static = bundle["static_adj"]
        if static is None or static.shape != (node_count, node_count):
            _warn(f"{dataset}: static_adj missing or has unexpected shape", warnings)
            static_nonzero = ""
            static_density = ""
            static_out = np.zeros(node_count)
            static_in = np.zeros(node_count)
        else:
            static_array = np.asarray(static)
            offdiag = ~np.eye(node_count, dtype=bool)
            static_offdiag = static_array[offdiag]
            static_nonzero = int(np.count_nonzero(static_offdiag))
            possible = node_count * max(node_count - 1, 0)
            static_density = float(static_nonzero / possible) if possible else ""
            static_out = np.count_nonzero(static_array * offdiag, axis=1)
            static_in = np.count_nonzero(static_array * offdiag, axis=0)
        report = bundle["build_report"]
        summary.update(
            {
                "static_sigma_km": report.get("static_sigma_km", ""),
                "static_nonzero_offdiag": static_nonzero,
                "static_density": static_density,
            }
        )
        graph_summaries[dataset] = summary

        raw, valid = _split_valid_values(bundle["splits"]["validation"])
        if raw.shape[1] == node_count:
            counts = valid.sum(axis=0)
            sums = np.where(valid, raw, 0.0).sum(axis=0)
            means = np.divide(
                sums,
                counts,
                out=np.full(node_count, np.nan, dtype=np.float64),
                where=counts > 0,
            )
            p90 = np.full(node_count, np.nan, dtype=np.float64)
            for node in range(node_count):
                values = raw[valid[:, node], node]
                if values.size:
                    p90[node] = np.percentile(values, 90)
        else:
            means = np.full(node_count, np.nan)
            p90 = np.full(node_count, np.nan)

        stations = bundle["stations"]
        if len(stations) != node_count or not {"latitude", "longitude"}.issubset(stations.columns):
            _warn(f"{dataset}: station coordinates do not match N={node_count}", warnings)
            distances = np.full((node_count, node_count), np.nan)
        else:
            distances = _haversine_matrix(stations)
        station_values[dataset] = {
            "mean_val_pm25": means,
            "p90_val_pm25": p90,
            "static_out_degree": static_out,
            "static_in_degree": static_in,
            "neighbours_300km": (
                np.sum(distances <= 300.0, axis=1) - 1
                if np.isfinite(distances).all()
                else np.full(node_count, np.nan)
            ),
            "cone_out_degree": summary["city_out_degree"],
            "cone_in_degree": summary["city_in_degree"],
        }

    cone90 = graph_summaries.get("knowair_cone90", {}).get("mean_edges_per_step", 0.0)
    graph_rows: list[dict[str, Any]] = []
    station_rows: list[dict[str, Any]] = []
    for dataset, bundle in bundles.items():
        summary = graph_summaries.get(dataset)
        if summary is None:
            continue
        row = {
            "dataset": dataset,
            "cone": "90" if dataset.endswith("cone90") else "45",
            "validation_mean_nonself_edges_per_step": summary["mean_nonself_edges"],
            "validation_min_nonself_edges_per_step": summary["min_nonself_edges"],
            "validation_max_nonself_edges_per_step": summary["max_nonself_edges"],
            "mean_in_degree_per_city": summary["mean_in_degree"],
            "mean_out_degree_per_city": summary["mean_out_degree"],
            "fraction_possible_edges": summary["fraction_possible_edges"],
            "static_sigma_km": summary["static_sigma_km"],
            "static_nonzero_offdiag": summary["static_nonzero_offdiag"],
            "static_density": summary["static_density"],
            "cone45_to_cone90_edge_ratio": (
                summary["mean_edges_per_step"] / cone90 if cone90 else ""
            ),
        }
        graph_rows.append(row)

    station_source = bundles.get("knowair_cone90") or next(iter(bundles.values()), None)
    if station_source is not None:
        station_frame = station_source["stations"]
        node_count = int(station_source["metadata"].get("N", 0))
        cone90_info = station_values.get("knowair_cone90", {})
        cone45_info = station_values.get("knowair_cone45", {})
        for node in range(node_count):
            record: dict[str, Any] = {
                "node_idx": node,
                "mean_val_pm25_ug_m3": _at(cone90_info.get("mean_val_pm25"), node),
                "val_pm25_p90_ug_m3": _at(cone90_info.get("p90_val_pm25"), node),
                "mean_wind_cone90_out_degree": _at(cone90_info.get("cone_out_degree"), node),
                "mean_wind_cone90_in_degree": _at(cone90_info.get("cone_in_degree"), node),
                "mean_wind_cone45_out_degree": _at(cone45_info.get("cone_out_degree"), node),
                "mean_wind_cone45_in_degree": _at(cone45_info.get("cone_in_degree"), node),
                "static_out_degree": _at(cone90_info.get("static_out_degree"), node),
                "static_in_degree": _at(cone90_info.get("static_in_degree"), node),
                "neighbours_within_300km": _at(cone90_info.get("neighbours_300km"), node),
            }
            if node < len(station_frame):
                for name in ("city_id", "city_name", "latitude", "longitude"):
                    record[name] = station_frame.iloc[node].get(name, "")
            else:
                record.update({"city_id": "", "city_name": "", "latitude": "", "longitude": ""})
            station_rows.append(record)
    return graph_rows, station_rows, graph_summaries


def _at(values: Any, index: int) -> Any:
    if values is None or index >= len(values):
        return ""
    value = values[index]
    return value.item() if isinstance(value, np.generic) else value


def _metric_values(metrics: dict[str, Any]) -> dict[str, float]:
    values: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            if key == "per_horizon_mae":
                for horizon, horizon_value in value.items():
                    number = _finite_float(horizon_value)
                    if number is not None:
                        values[f"per_horizon_mae_{horizon}"] = number
            else:
                for subkey, subvalue in value.items():
                    number = _finite_float(subvalue)
                    if number is not None:
                        values[f"{key}_{subkey}"] = number
        else:
            number = _finite_float(value)
            if number is not None:
                values[key] = number
    return values


def _target_arrays(bundle: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    validation = bundle["splits"]["validation"]
    starts = validation.get("sample_start_indices")
    raw = validation.get("PM25_raw")
    y_mask = validation.get("Y_mask")
    timestamps = validation.get("timestamps")
    if starts is None or raw is None or y_mask is None or timestamps is None:
        raise ValueError(f"{bundle['dataset']}: required validation arrays are missing")
    starts = np.asarray(starts, dtype=np.int64)
    target_indices = starts[:, None] + T_IN + np.arange(T_OUT, dtype=np.int64)[None, :]
    targets = np.asarray(raw[target_indices], dtype=np.float64)
    valid = np.asarray(y_mask[target_indices]) > 0
    eval_mask = bundle["eval_node_mask"]
    if eval_mask is not None:
        if eval_mask.shape != (targets.shape[2],):
            raise ValueError(f"{bundle['dataset']}: eval_node_mask shape mismatch")
        valid &= np.asarray(eval_mask, dtype=bool)[None, None, :]
    valid &= np.isfinite(targets)
    target_timestamp_values = np.asarray(timestamps)[target_indices]
    target_timestamps = pd.to_datetime(
        target_timestamp_values.reshape(-1),
        utc=True,
        errors="coerce",
    ).to_numpy().reshape(target_timestamp_values.shape)
    return starts, targets, valid, target_timestamps


def _score(values: np.ndarray, valid: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    selected = valid & np.isfinite(values) & np.isfinite(prediction)
    count = int(selected.sum())
    if not count:
        return {"mae": "", "rmse": "", "bias": "", "r2": "", "count": 0}
    observed = values[selected]
    predicted = prediction[selected]
    error = predicted - observed
    denominator = float(np.square(observed - observed.mean()).sum())
    r2 = 1.0 - float(np.square(error).sum()) / denominator if denominator > 0 else ""
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "bias": float(error.mean()),
        "r2": r2,
        "count": count,
    }


def _read_history(run: dict[str, Any], warnings: list[str]) -> pd.DataFrame:
    path = run["history_path"]
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, pd.errors.ParserError, UnicodeError) as error:
        _warn(f"Could not read history {run['path']}: {error}", warnings)
        return pd.DataFrame()


def _predictions_for_run(
    run: dict[str, Any],
    bundle: dict[str, Any],
    warnings: list[str],
    missing_prediction_runs: list[str],
) -> dict[str, Any] | None:
    starts, targets, valid, target_timestamps = _target_arrays(bundle)
    if run["model"] in ("persistence_t1", "persistence_t24"):
        raw = bundle["splits"]["validation"].get("PM25_raw")
        if raw is None:
            _warn(f"{run['path']}: PM25_raw unavailable for persistence reconstruction", warnings)
            return None
        raw = np.asarray(raw)
        if run["model"] == "persistence_t1":
            anchors = raw[starts + T_IN - 1]
            prediction = np.broadcast_to(anchors[:, None, :], targets.shape)
        else:
            source_indices = starts[:, None] + np.arange(T_OUT, dtype=np.int64)[None, :]
            prediction = np.asarray(raw[source_indices], dtype=np.float64)
    elif not run["has_predictions"]:
        missing_prediction_runs.append(f"{run['dataset']}/{run['model']}/seed_{run['seed']}")
        return None
    else:
        try:
            prediction = np.load(run["prediction_path"], mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError) as error:
            _warn(f"Could not load predictions for {run['path']}: {error}", warnings)
            missing_prediction_runs.append(run["path"])
            return None
    if prediction.shape != targets.shape:
        _warn(
            f"{run['path']}: prediction shape {prediction.shape} != target shape {targets.shape}",
            warnings,
        )
        missing_prediction_runs.append(run["path"])
        return None

    prediction_finite = np.isfinite(prediction)
    invalid_predictions = valid & ~prediction_finite
    if invalid_predictions.any():
        _warn(
            f"{run['path']}: {int(invalid_predictions.sum())} non-finite predictions "
            "on valid targets; excluding those cells from derived tables",
            warnings,
        )
    scoring_valid = valid & prediction_finite
    score = _score(targets, valid, np.asarray(prediction, dtype=np.float64))
    stored_mae = _finite_float(run["metrics"].get("masked_mae"))
    recomputed_mae = score["mae"]
    if (
        stored_mae is not None
        and isinstance(recomputed_mae, (int, float))
        and abs(float(recomputed_mae) - stored_mae) > 1e-3
    ):
        _warn(
            f"{run['path']}: recomputed masked_mae={recomputed_mae:.8f} differs "
            f"from metrics.json={stored_mae:.8f} by more than 1e-3",
            warnings,
        )
    _log(f"scoring validation predictions: {run['path']}")
    per_station_rows: list[dict[str, Any]] = []
    stations = bundle["stations"]
    for node in range(targets.shape[2]):
        station_score = _score(
            targets[:, :, node],
            scoring_valid[:, :, node],
            np.asarray(prediction[:, :, node], dtype=np.float64),
        )
        station = stations.iloc[node] if node < len(stations) else pd.Series(dtype=object)
        per_station_rows.append(
            {
                "dataset": run["dataset"],
                "model": run["model"],
                "cone": run["cone"],
                "seed": "" if run["seed"] is None else run["seed"],
                "path": run["path"],
                "node_idx": node,
                "city_id": station.get("city_id", ""),
                "city_name": station.get("city_name", ""),
                "masked_mae_ug_m3": station_score["mae"],
                "masked_rmse_ug_m3": station_score["rmse"],
                "count": station_score["count"],
            }
        )

    per_horizon_rows: list[dict[str, Any]] = []
    for horizon in range(T_OUT):
        horizon_score = _score(
            targets[:, horizon, :],
            scoring_valid[:, horizon, :],
            np.asarray(prediction[:, horizon, :], dtype=np.float64),
        )
        per_horizon_rows.append(
            {
                "dataset": run["dataset"],
                "model": run["model"],
                "cone": run["cone"],
                "seed": "" if run["seed"] is None else run["seed"],
                "path": run["path"],
                "horizon_step": horizon + 1,
                "horizon_hours": (horizon + 1) * STEP_HOURS,
                "mae_ug_m3": horizon_score["mae"],
                "rmse_ug_m3": horizon_score["rmse"],
                "r2": horizon_score["r2"],
                "count": horizon_score["count"],
            }
        )

    bin_rows = _error_groups(
        run,
        targets,
        scoring_valid,
        np.asarray(prediction, dtype=np.float64),
        target_timestamps,
    )
    return {
        "run": run,
        "prediction": prediction,
        "targets": targets,
        "valid": scoring_valid,
        "starts": starts,
        "target_timestamps": target_timestamps,
        "per_station_rows": per_station_rows,
        "per_horizon_rows": per_horizon_rows,
        "bin_rows": bin_rows,
        "metric_values": _metric_values(run["metrics"]),
    }


def _error_groups(
    run: dict[str, Any],
    targets: np.ndarray,
    valid: np.ndarray,
    prediction: np.ndarray,
    timestamps: np.ndarray,
) -> list[dict[str, Any]]:
    groups: list[tuple[str, list[tuple[str, np.ndarray]]]] = []
    thresholds = (0.0, 35.0, 75.0, 150.0, 300.0, np.inf)
    labels = ("0-35", "35-75", "75-150", "150-300", ">300")
    bin_groups = []
    for index, label in enumerate(labels):
        lower, upper = thresholds[index], thresholds[index + 1]
        condition = (targets >= lower) & (targets < upper if np.isfinite(upper) else targets > lower)
        bin_groups.append((label, condition))
    groups.append(("observed_pm25_bin", bin_groups))

    times = pd.to_datetime(timestamps.reshape(-1), utc=True, errors="coerce")
    month_labels = times.strftime("%Y-%m").to_numpy(dtype=object)
    month_labels[times.isna()] = ""
    months = month_labels.reshape(targets.shape[:2])
    month_groups = [(month, months == month) for month in sorted(set(months.ravel()) - {""})]
    groups.append(("month_utc", month_groups))

    hours = times.hour.to_numpy(dtype=np.int16).reshape(targets.shape[:2])
    hour_groups = [(f"{hour:02d}", hours == hour) for hour in range(0, 24, STEP_HOURS)]
    groups.append(("hour_utc", hour_groups))

    seasons_by_month = {
        12: "winter", 1: "winter", 2: "winter",
        3: "spring", 4: "spring", 5: "spring",
        6: "summer", 7: "summer", 8: "summer",
        9: "autumn", 10: "autumn", 11: "autumn",
    }
    month_numbers = times.month.to_numpy(dtype=np.int16)
    seasons = np.asarray(
        [seasons_by_month.get(int(month), "") for month in month_numbers],
        dtype=object,
    ).reshape(targets.shape[:2])
    season_groups = [(season, seasons == season) for season in ("winter", "spring", "summer", "autumn")]
    groups.append(("season_utc", season_groups))

    rows: list[dict[str, Any]] = []
    for group_type, slices in groups:
        for group_value, group_mask in slices:
            expanded = (
                group_mask
                if group_mask.ndim == 3
                else np.broadcast_to(group_mask[:, :, None], targets.shape)
            )
            score = _score(targets, valid & expanded, prediction)
            rows.append(
                {
                    "dataset": run["dataset"],
                    "model": run["model"],
                    "cone": run["cone"],
                    "seed": "" if run["seed"] is None else run["seed"],
                    "path": run["path"],
                    "group_type": group_type,
                    "group_value": group_value,
                    "mae_ug_m3": score["mae"],
                    "bias_ug_m3": score["bias"],
                    "count": score["count"],
                }
            )
    return rows


def _make_metrics_rows(runs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str], dict[tuple[str, str, int | None], dict[str, float]]]:
    rows: list[dict[str, Any]] = []
    all_metric_keys: set[str] = set(METRIC_KEYS)
    metric_lookup: dict[tuple[str, str, int | None], dict[str, float]] = {}
    for run in runs:
        metrics = run["metrics"]
        values = _metric_values(metrics)
        all_metric_keys.update(values)
        metric_lookup[(run["dataset"], run["model"], run["seed"])] = values
        rows.append(
            {
                "dataset": run["dataset"],
                "model": run["model"],
                "cone": run["cone"],
                "seed": "" if run["seed"] is None else run["seed"],
                "path": run["path"],
                **values,
            }
        )
    ordered = list(METRIC_KEYS)
    ordered.extend(sorted(all_metric_keys - set(ordered)))
    columns = ["dataset", "model", "cone", "seed", "path", *ordered]
    return rows, columns, metric_lookup


def _build_summary(
    runs: list[dict[str, Any]],
    metric_lookup: dict[tuple[str, str, int | None], dict[str, float]],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[tuple[int | None, float]]] = {}
    for run in runs:
        if run["model"] in NEURAL_MODELS and run["seed"] not in SEEDS:
            continue
        values = metric_lookup.get((run["dataset"], run["model"], run["seed"]), {})
        for metric, value in values.items():
            grouped.setdefault((run["dataset"], run["model"], metric), []).append(
                (run["seed"], value)
            )
    rows = []
    for (dataset, model, metric), items in sorted(grouped.items()):
        deterministic = model in BASELINE_MODELS
        seed_values = [value for seed, value in items if seed is not None]
        unique_seeds = {seed for seed, _ in items if seed is not None}
        values = [value for _, value in items]
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "cone": "90" if dataset.endswith("cone90") else "45",
                "metric": metric,
                "n_seeds": len(unique_seeds) if not deterministic else 1,
                "mean": float(np.mean(values)) if values else "",
                "sample_sd": (
                    float(np.std(seed_values, ddof=1))
                    if not deterministic and len(unique_seeds) > 1
                    else ""
                ),
            }
        )
    return rows


def _build_epochs(
    runs: list[dict[str, Any]],
    warnings: list[str],
) -> tuple[list[dict[str, Any]], dict[str, pd.DataFrame]]:
    rows: list[dict[str, Any]] = []
    histories: dict[str, pd.DataFrame] = {}
    for run in runs:
        if run["model"] not in NEURAL_MODELS:
            continue
        history = _read_history(run, warnings)
        histories[run["path"]] = history
        if history.empty:
            continue
        if "val_loss" not in history.columns:
            _warn(f"{run['path']}: history.csv has no val_loss column", warnings)
            best_index = -1
        else:
            losses = pd.to_numeric(history["val_loss"], errors="coerce")
            best_index = int(losses.idxmin()) if losses.notna().any() else -1
        for index, item in history.iterrows():
            rows.append(
                {
                    "dataset": run["dataset"],
                    "model": run["model"],
                    "cone": run["cone"],
                    "seed": run["seed"],
                    "path": run["path"],
                    "epoch": item.get("epoch", index + 1),
                    "train_loss": item.get("train_loss", ""),
                    "val_loss": item.get("val_loss", ""),
                    "lr": item.get("lr", ""),
                    "seconds": item.get("seconds", ""),
                    "best": index == best_index,
                }
            )
    return rows, histories


def _lookup_any(sources: list[dict[str, Any]], names: tuple[str, ...]) -> Any:
    for source in sources:
        for name in names:
            if name in source and source[name] not in (None, ""):
                return source[name]
    return ""


def _run_time_rows(
    runs: list[dict[str, Any]],
    histories: dict[str, pd.DataFrame],
) -> list[dict[str, Any]]:
    rows = []
    for run in runs:
        config = run["config"]
        run_log = run["run_log"]
        run_time = run["run_time"]
        timing = run["timing"] or {}
        nested_hyper = run_log.get("hyperparameters", {})
        if not isinstance(nested_hyper, dict):
            nested_hyper = {}
        sources = [run_time, run_log, config, nested_hyper]
        history = histories.get(run["path"], pd.DataFrame())
        best_epoch: Any = ""
        best_val_loss: Any = ""
        epochs_run: Any = ""
        if not history.empty:
            epochs_run = len(history)
            if "val_loss" in history.columns:
                losses = pd.to_numeric(history["val_loss"], errors="coerce")
                if losses.notna().any():
                    best_index = int(losses.idxmin())
                    best_row = history.loc[best_index]
                    best_epoch = best_row.get("epoch", best_index + 1)
                    best_val_loss = best_row.get("val_loss", "")
        if epochs_run == "":
            epochs_run = _lookup_any(sources, ("epochs_run", "completed_epochs"))

        fit_seconds = _lookup_any(sources, ("fit_seconds", "training_seconds"))
        inference_seconds = _lookup_any(sources, ("inference_seconds",))
        wall_seconds = _lookup_any(sources, ("wall_clock_seconds", "wall_seconds", "seconds"))
        if wall_seconds == "" and timing:
            wall_seconds = timing.get("seconds", "")
        if wall_seconds == "" and "seconds" in history.columns:
            seconds = pd.to_numeric(history["seconds"], errors="coerce")
            if seconds.notna().any():
                wall_seconds = float(seconds.sum())
        if wall_seconds == "" and fit_seconds != "" and inference_seconds != "":
            fit_value, inference_value = _finite_float(fit_seconds), _finite_float(inference_seconds)
            if fit_value is not None and inference_value is not None:
                wall_seconds = fit_value + inference_value
        if best_epoch == "":
            best_epoch = _lookup_any(sources, ("best_epoch",))
        if best_val_loss == "":
            best_val_loss = _lookup_any(sources, ("best_val_loss", "best_validation_loss"))
        peak_memory = _lookup_any(
            sources, ("peak_gpu_memory_gb", "peak_gpu_memory")
        )
        if peak_memory == "":
            for name in ("peak_gpu_memory_gb", "peak_gpu_memory"):
                if name in history.columns:
                    values = pd.to_numeric(history[name], errors="coerce")
                    if values.notna().any():
                        peak_memory = float(values.max())
                        break
        rows.append(
            {
                "dataset": run["dataset"],
                "model": run["model"],
                "cone": run["cone"],
                "seed": "" if run["seed"] is None else run["seed"],
                "path": run["path"],
                "wall_clock_seconds": wall_seconds,
                "fit_seconds": fit_seconds,
                "inference_seconds": inference_seconds,
                "epochs_run": epochs_run,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "peak_gpu_memory_gb": peak_memory,
                "parameter_count": _lookup_any(
                    sources, ("parameter_count", "num_parameters")
                ),
                "batch_size": _lookup_any(sources, ("batch_size",)),
            }
        )
    return rows


def _build_hyperparameters(runs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    keys: set[str] = set()
    for run in runs:
        config = run["config"]
        if not config and isinstance(run["run_log"].get("hyperparameters"), dict):
            config = run["run_log"]["hyperparameters"]
        flat: dict[str, Any] = {}
        _flatten("", config, flat)
        row = {
            "dataset": run["dataset"],
            "model": run["model"],
            "cone": run["cone"],
            "seed": "" if run["seed"] is None else run["seed"],
            "path": run["path"],
        }
        row.update(flat)
        keys.update(row)
        rows.append(row)
    columns = ["dataset", "model", "cone", "seed", "path", *sorted(keys - {"dataset", "model", "cone", "seed", "path"})]
    return rows, columns


def _hyperparameter_warnings(runs: list[dict[str, Any]], warnings: list[str]) -> None:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    ignored = {"seed", "device", "smoke", "target_mean", "target_std"}
    for run in runs:
        if run["model"] not in NEURAL_MODELS:
            continue
        config = run["config"]
        if not config and isinstance(run["run_log"].get("hyperparameters"), dict):
            config = run["run_log"]["hyperparameters"]
        flat: dict[str, Any] = {}
        _flatten("", config, flat)
        normalized = {
            key: json.dumps(value, sort_keys=True, default=str)
            for key, value in flat.items()
            if key.split(".")[-1] not in ignored
        }
        groups.setdefault((run["dataset"], run["model"]), []).append(normalized)
    for key, configs in groups.items():
        all_keys = set().union(*(config.keys() for config in configs))
        for name in sorted(all_keys):
            values = sorted({config[name] for config in configs if name in config})
            if len(values) > 1:
                _warn(
                    f"Mismatched hyperparameter {name} in {key[0]}/{key[1]}: {values}",
                    warnings,
                )


def _paired_differences(
    runs: list[dict[str, Any]],
    metric_lookup: dict[tuple[str, str, int | None], dict[str, float]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def append_pair(
        dataset_label: str,
        comparison_type: str,
        dataset_a: str,
        model_a: str,
        dataset_b: str,
        model_b: str,
        common_seeds: list[int],
        cone_a: str,
        cone_b: str,
    ) -> None:
        metric_names: set[str] = set()
        for seed in common_seeds:
            for model, dataset in ((model_a, dataset_a), (model_b, dataset_b)):
                metric_names.update(metric_lookup.get((dataset, model, seed), {}).keys())
        for metric in sorted(metric_names):
            paired: list[tuple[int, float]] = []
            for seed in common_seeds:
                left = metric_lookup.get((dataset_a, model_a, seed), {}).get(metric)
                right = metric_lookup.get((dataset_b, model_b, seed), {}).get(metric)
                if left is not None and right is not None:
                    paired.append((seed, right - left))
            differences = np.asarray([difference for _, difference in paired], dtype=np.float64)
            mean = float(differences.mean()) if differences.size else ""
            sd = float(differences.std(ddof=1)) if differences.size > 1 else ""
            for seed, difference in paired:
                rows.append(
                    {
                        "comparison_type": comparison_type,
                        "dataset": dataset_label,
                        "dataset_a": dataset_a,
                        "dataset_b": dataset_b,
                        "cone_a": cone_a,
                        "cone_b": cone_b,
                        "model_a": model_a,
                        "model_b": model_b,
                        "metric": metric,
                        "seed": seed,
                        "difference_b_minus_a": difference,
                        "mean_difference": mean,
                        "sample_sd_difference": sd,
                        "n_paired_seeds": len(paired),
                    }
                )

    for dataset in DATASETS:
        models = sorted(
            {
                run["model"]
                for run in runs
                if run["dataset"] == dataset and run["model"] in NEURAL_MODELS
            }
        )
        for model_a, model_b in itertools.combinations(models, 2):
            seeds_a = {
                seed
                for ds, candidate_model, seed in metric_lookup
                if ds == dataset and candidate_model == model_a and seed in SEEDS
            }
            seeds_b = {
                seed
                for ds, candidate_model, seed in metric_lookup
                if ds == dataset and candidate_model == model_b and seed in SEEDS
            }
            common = sorted(seeds_a & seeds_b)
            cone = "90" if dataset.endswith("cone90") else "45"
            append_pair(
                dataset, "within_dataset", dataset, model_a, dataset, model_b,
                common, cone, cone,
            )

    cone90 = next((dataset for dataset in DATASETS if dataset.endswith("cone90")), None)
    cone45 = next((dataset for dataset in DATASETS if dataset.endswith("cone45")), None)
    if cone90 is not None and cone45 is not None:
        common = sorted(
            seed
            for seed in SEEDS
            if (cone45, "dynamic", seed) in metric_lookup
            and (cone90, "dynamic", seed) in metric_lookup
        )
        append_pair(
            "dynamic_cone45_vs_cone90",
            "cross_cone",
            cone45,
            "dynamic",
            cone90,
            "dynamic",
            common,
            "45",
            "90",
        )
    return rows


def _prediction_sample(
    bundles: dict[str, dict[str, Any]],
    prediction_results: list[dict[str, Any]],
    warnings: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for dataset, bundle in bundles.items():
        station = bundle["stations"]
        station_values = _split_valid_values(bundle["splits"]["validation"])
        raw, valid = station_values
        node_count = int(bundle["metadata"].get("N", 0))
        if raw.ndim != 2 or raw.shape[1] != node_count:
            continue
        means = np.full(node_count, np.nan)
        for node in range(node_count):
            values = raw[valid[:, node], node]
            if values.size:
                means[node] = values.mean()
        finite = np.flatnonzero(np.isfinite(means))
        if finite.size < 6:
            _warn(f"{dataset}: fewer than six cities have validation PM2.5", warnings)
            continue
        order = finite[np.argsort(means[finite])]
        selected = list(order[:3]) + list(order[-3:])
        split = bundle["splits"]["validation"]
        times = split.get("timestamps")
        mask = split.get("Y_mask")
        starts = split.get("sample_start_indices")
        if times is None or mask is None or starts is None:
            continue
        timestamps = pd.to_datetime(np.asarray(times), utc=True, errors="coerce")
        start_to_row = {int(value): index for index, value in enumerate(np.asarray(starts))}
        target_count = len(timestamps)
        first_target_index = T_IN + T_OUT - 1
        sample_count = int(14 * 24 / STEP_HOURS)
        target_indices = range(
            first_target_index,
            min(first_target_index + sample_count, target_count),
        )
        result_runs = [
            result
            for result in prediction_results
            if result["run"]["dataset"] == dataset
            and (
                result["run"]["model"] in BASELINE_MODELS
                or (
                    result["run"]["model"] in NEURAL_MODELS
                    and result["run"]["seed"] == 42
                )
            )
        ]
        if not result_runs:
            _warn(f"{dataset}: no seed-42 or deterministic predictions for sample export", warnings)
        for result in result_runs:
            run = result["run"]
            prediction = result["prediction"]
            for target_index in target_indices:
                start_3h = target_index - T_IN
                start_24h = target_index - (T_IN + T_OUT - 1)
                row_3h = start_to_row.get(start_3h)
                row_24h = start_to_row.get(start_24h)
                if row_3h is None or row_24h is None:
                    continue
                for node in selected:
                    if node >= len(station):
                        continue
                    info = station.iloc[node]
                    observed_valid = bool(np.asarray(mask[target_index, node]) > 0)
                    rows.append(
                        {
                            "dataset": dataset,
                            "cone": run["cone"],
                            "model": run["model"],
                            "seed": "" if run["seed"] is None else run["seed"],
                            "target_timestamp_utc": (
                                timestamps[target_index].isoformat()
                                if not pd.isna(timestamps[target_index])
                                else ""
                            ),
                            "node_idx": node,
                            "city_id": info.get("city_id", ""),
                            "city_name": info.get("city_name", ""),
                            "city_rank": (
                                "lowest_1_to_3"
                                if node in order[:3]
                                else "highest_1_to_3"
                            ),
                            "mean_val_pm25_ug_m3": float(means[node]),
                            "observed_ug_m3": (
                                float(raw[target_index, node])
                                if observed_valid and np.isfinite(raw[target_index, node])
                                else ""
                            ),
                            "prediction_3h_ahead_ug_m3": float(prediction[row_3h, 0, node]),
                            "prediction_24h_ahead_ug_m3": float(prediction[row_24h, T_OUT - 1, node]),
                        }
                    )
    return rows


def _log_files(results_root: Path) -> list[str]:
    log_dir = results_root / "run_logs"
    if not log_dir.is_dir():
        return []
    return sorted(path.name for path in log_dir.glob("*.log") if path.is_file())


def _write_readme(
    output_dir: Path,
    warnings: list[str],
    missing_predictions: list[str],
    runs: list[dict[str, Any]],
    log_names: list[str],
    csv_columns: dict[str, list[str]],
) -> None:
    lines = [
        "KnowAir Dataset E report data",
        "",
        "All exported concentration/error fields are raw PM2.5 in ug/m3; z-space values are not exported.",
        "The data use 3-hourly steps and UTC timestamps. Only train and validation split arrays were opened.",
        "No test-split folder or array was opened. Test counts come from top-level metadata; test dates and raw PM2.5 statistics are blank.",
        "Validation window alignment matches run_e.py: history [s,s+8), targets [s+8,s+16).",
        "Persistence t1 predicts PM25_raw[s+7] at every horizon; persistence t24 predicts PM25_raw[s+h] for target step s+8+h. These validation predictions are reconstructed in memory and checked against metrics.json masked_mae within 1e-3.",
        "Other validation predictions are raw-unit (windows, 8, nodes); source .npy files are read-only and are not copied.",
        "",
        "R2 definitions copied from the masked validation metric implementation:",
        "- spatial_median_r2: for each validation window and horizon, compute R2 across valid cities (when at least two valid, non-constant targets); report the median across those window/horizon R2 values.",
        "- temporal_median_r2: for each horizon and city, compute R2 across valid validation windows (when at least two valid, non-constant targets); report the median across those horizon/city R2 values.",
        "- Per-horizon R2 in per_horizon_metrics.csv is one pooled R2 across all valid window-city pairs at that target horizon.",
        "",
        "File columns:",
    ]
    for name in sorted(csv_columns):
        lines.append(f"- {name}: {', '.join(csv_columns[name])}")
    lines.extend(
        [
            "",
            "Interpretation details:",
            "- error_by_bins.csv bins are lower-inclusive/upper-exclusive: [0,35), [35,75), [75,150), [150,300), and >300 ug/m3; bias is prediction minus observation.",
            "- Month and season group by target timestamp in UTC; seasons are meteorological (DJF/MAM/JJA/SON). Hour groups are UTC 00, 03, 06, 09, 12, 15, 18, and 21.",
            "- The 14-day prediction sample begins at validation timestamp index 15 so both 3h and 24h-ahead forecasts exist for each sampled target timestamp. Predictions use seed 42 for neural models and the deterministic output where available.",
            "- Ridge-AR and persistence baselines are treated as deterministic; summary SD is blank for them.",
            "- Paired differences are model_b minus model_a, use same-seed runs, and include within-dataset neural-model pairs plus a separately labelled dynamic cone45-versus-cone90 comparison.",
            "- Runs with validation_predictions.npy:",
        ]
    )
    prediction_runs = [run for run in runs if run["has_predictions"]]
    lines.extend(
        f"  - {run['dataset']}/{run['model']}/seed_{run['seed']}: {run['path']}"
        for run in prediction_runs
    )
    if not prediction_runs:
        lines.append("  - none")
    lines.append(
        "- Persistence predictions are reconstructed even when validation_predictions.npy is absent. Other runs without usable predictions are skipped in per-station, per-horizon, error-bin, and sample tables:"
    )
    lines.extend(f"  - {item}" for item in sorted(set(missing_predictions)))
    if not missing_predictions:
        lines.append("  - none")
    lines.extend(
        [
            "",
            "Run files:",
            "- run_times_e.csv is read as a timing index.",
            "- results_data_e/run_logs/*.log are listed only; their contents are not read or copied.",
            *[f"  - {name}" for name in log_names],
            "",
            "Warnings and missing/inconsistent items:",
        ]
    )
    if warnings:
        lines.extend(f"- {warning}" for warning in warnings)
    else:
        lines.append("- none")
    lines.extend(
        [
            "",
            f"Discovered run folders: {len(runs)}.",
            "Peak GPU memory and parameter count remain blank when absent from run_log.json/config.json/history.csv/run_times_e.csv; checkpoint files were not opened.",
        ]
    )
    (output_dir / "README_report_data_e.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    results_root = PROJECT_ROOT / "results_data_e"
    built_root = PROJECT_ROOT / "data_e" / "built"
    output_dir = results_root / "report_data"
    output_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    missing_predictions: list[str] = []
    written_tables: list[str] = []
    failed_tables: list[str] = []

    def record_table_failure(name: str) -> None:
        detail = traceback.format_exc()
        _log(f"ERROR creating {name}:\n{detail}")
        warnings.append(f"Failed to create {name}")
        if name not in failed_tables:
            failed_tables.append(name)

    def capture_table(name: str, factory: Any, fallback: Any, *args: Any) -> Any:
        try:
            return factory(*args)
        except Exception:
            record_table_failure(name)
            return fallback

    _log("starting validation-only Dataset E report collation")

    timing_rows = _load_timing_rows(results_root / "run_times_e.csv", warnings)
    runs = _discover_runs(results_root, timing_rows, warnings)
    _log(f"discovered {len(runs)} run folders")

    count_summary: dict[tuple[str, str], set[int]] = {}
    for run in runs:
        key = (run["dataset"], run["model"])
        count_summary.setdefault(key, set())
        if run["seed"] is not None:
            count_summary[key].add(int(run["seed"]))
    _log("run counts by dataset/model (distinct neural seeds):")
    for key in sorted(
        (dataset, model)
        for dataset in DATASETS
        for model in (*NEURAL_MODELS, *BASELINE_MODELS)
    ):
        count = len(count_summary.get(key, set()))
        run_count = sum(
            run["dataset"] == key[0] and run["model"] == key[1]
            for run in runs
        )
        _log(f"  {key[0]},{key[1]},runs={run_count},distinct_seeds={count}")

    stations_path = PROJECT_ROOT / "data_e" / "data_knowair" / "external" / "knowair" / "stations_knowair.csv"
    bundles: dict[str, dict[str, Any]] = {}
    for dataset in DATASETS:
        _log(f"reading top-level metadata and train/validation arrays for {dataset}")
        bundles[dataset] = _load_dataset(dataset, built_root, stations_path, warnings)
    for run in runs:
        metadata = bundles.get(run["dataset"], {}).get("metadata", {})
        expected_cells = _finite_float(metadata.get("expected_val_cells"))
        stored_cells = _finite_float(run["metrics"].get("valid_cells"))
        if (
            expected_cells is not None
            and stored_cells is not None
            and stored_cells != expected_cells
        ):
            _warn(
                f"{run['path']}: valid_cells={stored_cells:g} != "
                f"metadata expected_val_cells={expected_cells:g}",
                warnings,
            )

    metrics_rows, metric_columns, metric_lookup = capture_table(
        "metrics_all_runs.csv",
        _make_metrics_rows,
        ([], list(METRIC_KEYS), {}),
        runs,
    )
    try:
        _hyperparameter_warnings(runs, warnings)
    except Exception:
        _log(f"ERROR checking hyperparameters:\n{traceback.format_exc()}")
        warnings.append("Failed to check hyperparameter consistency")
    epoch_rows, histories = capture_table(
        "epochs_all_runs.csv", _build_epochs, ([], {}), runs, warnings
    )

    run_time_rows = capture_table(
        "run_times.csv", _run_time_rows, [], runs, histories
    )
    hyper_rows, hyper_columns = capture_table(
        "hyperparameters.csv",
        _build_hyperparameters,
        ([], ["dataset", "model", "cone", "seed", "path"]),
        runs,
    )
    prediction_results: list[dict[str, Any]] = []
    station_metric_rows: list[dict[str, Any]] = []
    horizon_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    for run in runs:
        bundle = bundles.get(run["dataset"])
        if bundle is None:
            continue
        try:
            scored = _predictions_for_run(
                run,
                bundle,
                warnings,
                missing_predictions,
            )
        except Exception:
            _log(f"ERROR scoring predictions for {run['path']}:\n{traceback.format_exc()}")
            warnings.append(f"Failed to score predictions for {run['path']}")
            missing_predictions.append(run["path"])
            continue
        if scored is None:
            continue
        prediction_results.append(scored)
        for table_name, target_rows, key in (
            ("per_station_metrics.csv", station_metric_rows, "per_station_rows"),
            ("per_horizon_metrics.csv", horizon_rows, "per_horizon_rows"),
            ("error_by_bins.csv", bin_rows, "bin_rows"),
        ):
            try:
                target_rows.extend(scored[key])
            except Exception:
                record_table_failure(table_name)

    summary_rows = capture_table(
        "summary_mean_sd.csv", _build_summary, [], runs, metric_lookup
    )
    paired_rows = capture_table(
        "paired_seed_differences.csv", _paired_differences, [], runs, metric_lookup
    )
    dataset_info_rows = capture_table(
        "dataset_info.csv", _build_dataset_info, [], bundles, warnings
    )
    try:
        graph_rows, station_rows, _ = _build_graph_tables(bundles, warnings)
    except Exception:
        record_table_failure("graph_stats.csv")
        record_table_failure("stations_info.csv")
        graph_rows, station_rows = [], []
    sample_rows = capture_table(
        "predictions_sample.csv",
        _prediction_sample,
        [],
        bundles,
        prediction_results,
        warnings,
    )

    try:
        inventory_rows = [
            {
                "dataset": run["dataset"],
                "model": run["model"],
                "cone": run["cone"],
                "seed": "" if run["seed"] is None else run["seed"],
                "path": run["path"],
                "has_metrics_json": run["has_metrics_json"],
                "has_history_csv": run["has_history_csv"],
                "has_run_time": run["has_run_time"],
                "has_predictions": run["has_predictions"],
                "status": run["status"],
                "git_hash": (
                    run["run_log"].get("git_hash")
                    or run["run_log"].get("git_commit_hash")
                    or ""
                ),
                "timestamp": (
                    run["run_log"].get("timestamp_utc")
                    or run["run_log"].get("timestamp")
                    or ""
                ),
            }
            for run in runs
        ]
    except Exception:
        record_table_failure("inventory.csv")
        inventory_rows = []

    inventory_columns = [
        "dataset", "model", "cone", "seed", "path", "has_metrics_json",
        "has_history_csv", "has_run_time", "has_predictions", "status",
        "git_hash", "timestamp",
    ]
    summary_columns = [
        "dataset", "model", "cone", "metric", "n_seeds", "mean", "sample_sd",
    ]
    epoch_columns = [
        "dataset", "model", "cone", "seed", "path", "epoch", "train_loss",
        "val_loss", "lr", "seconds", "best",
    ]
    run_time_columns = [
        "dataset", "model", "cone", "seed", "path", "wall_clock_seconds",
        "fit_seconds", "inference_seconds", "epochs_run", "best_epoch",
        "best_val_loss", "peak_gpu_memory_gb", "parameter_count", "batch_size",
    ]
    station_metric_columns = [
        "dataset", "model", "cone", "seed", "path", "node_idx", "city_id",
        "city_name", "masked_mae_ug_m3", "masked_rmse_ug_m3", "count",
    ]
    horizon_columns = [
        "dataset", "model", "cone", "seed", "path", "horizon_step",
        "horizon_hours", "mae_ug_m3", "rmse_ug_m3", "r2", "count",
    ]
    error_columns = [
        "dataset", "model", "cone", "seed", "path", "group_type",
        "group_value", "mae_ug_m3", "bias_ug_m3", "count",
    ]
    paired_columns = [
        "comparison_type", "dataset", "dataset_a", "dataset_b", "cone_a",
        "cone_b", "model_a", "model_b", "metric", "seed",
        "difference_b_minus_a", "mean_difference", "sample_sd_difference",
        "n_paired_seeds",
    ]
    sample_columns = [
        "dataset", "cone", "model", "seed", "target_timestamp_utc", "node_idx",
        "city_id", "city_name", "city_rank", "mean_val_pm25_ug_m3",
        "observed_ug_m3", "prediction_3h_ahead_ug_m3",
        "prediction_24h_ahead_ug_m3",
    ]
    graph_columns = [
        "dataset", "cone", "validation_mean_nonself_edges_per_step",
        "validation_min_nonself_edges_per_step", "validation_max_nonself_edges_per_step",
        "mean_in_degree_per_city", "mean_out_degree_per_city",
        "fraction_possible_edges", "static_sigma_km", "static_nonzero_offdiag",
        "static_density", "cone45_to_cone90_edge_ratio",
    ]
    station_columns = [
        "node_idx", "city_id", "city_name", "latitude", "longitude",
        "mean_val_pm25_ug_m3", "val_pm25_p90_ug_m3",
        "mean_wind_cone90_out_degree", "mean_wind_cone90_in_degree",
        "mean_wind_cone45_out_degree", "mean_wind_cone45_in_degree",
        "static_out_degree", "static_in_degree", "neighbours_within_300km",
    ]

    _log("writing CSV/TXT report tables")
    csv_data = {
        "inventory.csv": (inventory_rows, inventory_columns),
        "metrics_all_runs.csv": (metrics_rows, metric_columns),
        "summary_mean_sd.csv": (summary_rows, summary_columns),
        "epochs_all_runs.csv": (epoch_rows, epoch_columns),
        "run_times.csv": (run_time_rows, run_time_columns),
        "hyperparameters.csv": (hyper_rows, hyper_columns),
        "dataset_info.csv": (dataset_info_rows, None),
        "graph_stats.csv": (graph_rows, graph_columns),
        "stations_info.csv": (station_rows, station_columns),
        "per_station_metrics.csv": (station_metric_rows, station_metric_columns),
        "per_horizon_metrics.csv": (horizon_rows, horizon_columns),
        "error_by_bins.csv": (bin_rows, error_columns),
        "paired_seed_differences.csv": (paired_rows, paired_columns),
        "predictions_sample.csv": (sample_rows, sample_columns),
    }
    readme_columns: dict[str, list[str]] = {}
    for name, (rows, columns) in csv_data.items():
        if name in failed_tables:
            continue
        try:
            if columns is None:
                all_columns: list[str] = []
                for row in rows:
                    for column in row:
                        if column not in all_columns:
                            all_columns.append(column)
                columns = all_columns
            _write_csv(output_dir / name, rows, columns)
            readme_columns[name] = columns
            written_tables.append(name)
        except Exception:
            record_table_failure(name)

    try:
        logs = _log_files(results_root)
    except Exception:
        _log(f"ERROR listing run logs:\n{traceback.format_exc()}")
        warnings.append("Failed to list run logs")
        logs = []
    try:
        output_bytes = sum(
            path.stat().st_size for path in output_dir.iterdir() if path.is_file()
        )
        if output_bytes > MAX_REPORT_BYTES:
            _warn(
                f"Report outputs total {output_bytes} bytes, above the ~30 MB target",
                warnings,
            )
    except OSError:
        _log(f"ERROR checking report output size:\n{traceback.format_exc()}")
        warnings.append("Failed to check report output size")
    try:
        _write_readme(
            output_dir,
            warnings,
            missing_predictions,
            runs,
            logs,
            readme_columns,
        )
        written_tables.append("README_report_data_e.txt")
    except Exception:
        record_table_failure("README_report_data_e.txt")

    _log(f"tables written: {', '.join(written_tables) if written_tables else 'none'}")
    _log(f"tables failed: {', '.join(failed_tables) if failed_tables else 'none'}")
    if failed_tables:
        raise SystemExit(1)
    _log(f"finished writing report data to {output_dir}")


if __name__ == "__main__":
    main()
