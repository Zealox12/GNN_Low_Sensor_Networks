from __future__ import annotations

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from config import PROJECT_ROOT, RESULTS_DIR


EXPECTED_VALID_CELLS = 161835
VARIANTS = ("A", "B", "C", "D", "F")
METRIC_COLUMNS = (
    "ioa",
    "mae_gt35",
    "mae_gtp90",
    "masked_mae",
    "masked_rmse",
    "nmae",
    "overall_r2",
    "per_horizon_mae",
    "smape",
    "spatial_median_r2",
    "temporal_median_r2",
    "valid_cells",
)
RUN_ARTIFACTS = (
    "metrics.json",
    "metrics.csv",
    "history.csv",
    "loss_curves.csv",
    "run_time.json",
    "run_log.json",
    "config.json",
)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _flatten(prefix: str, value: Any, output: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            _flatten(child, nested, output)
    elif isinstance(value, list):
        output[prefix] = json.dumps(value, sort_keys=True)
    else:
        output[prefix] = value


def _write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _infer_variant(path: Path) -> str | None:
    for part in path.parts:
        if re.fullmatch(r"[ABCDF]", part):
            return part
        if part.startswith("E_dense") or part.startswith("E_sparse"):
            return None
    return None


def _normalize_meteo(value: Any) -> str:
    text = str(value or "").strip().lower()
    if "weather_lstm" in text or "lstm" in text or "predicted" in text:
        return "weather_lstm"
    if "era5" in text or "oracle" in text:
        return "era5_oracle"
    return str(value or "").strip() or "not_applicable"


def _run_identity(root: Path, run_dir: Path) -> dict[str, Any]:
    config = _read_json(run_dir / "config.json")
    run_log = _read_json(run_dir / "run_log.json")
    combined = {**config, **run_log}
    architecture = config.get("architecture", {})
    hyperparameters = config.get("hyperparameters", {})
    if not isinstance(architecture, dict):
        architecture = {}
    if not isinstance(hyperparameters, dict):
        hyperparameters = {}

    variant = str(config.get("variant") or combined.get("variant") or _infer_variant(run_dir) or "")
    seed: int | None = None
    for value in (config.get("seed"), run_log.get("seed")):
        if value is not None:
            try:
                seed = int(value)
                break
            except (TypeError, ValueError):
                pass
    if seed is None:
        for part in run_dir.parts:
            match = re.fullmatch(r"seed[_-]?(\d+)", part, flags=re.IGNORECASE)
            if match:
                seed = int(match.group(1))
                break

    relative = run_dir.relative_to(root).parts
    lower_parts = [part.lower() for part in relative]
    phase_weather = "phase2_weather" in lower_parts
    phase3 = "phase3" in lower_parts

    meteo = (
        config.get("meteo_mode")
        or config.get("meteo")
        or config.get("weather_mode")
        or run_log.get("meteo_mode")
        or ("weather_lstm" if phase_weather else "era5_oracle")
    )
    meteo_mode = _normalize_meteo(meteo)

    run_tag = (
        config.get("run_tag")
        or architecture.get("graph_mode")
        or config.get("ablation")
        or hyperparameters.get("run_tag")
    )
    if "smoke" in lower_parts:
        smoke_idx = lower_parts.index("smoke")
        run_tag = "_".join(relative[smoke_idx:])
    strict_filled = "not_applicable"
    for part in lower_parts:
        if part in {"strict", "filled"}:
            strict_filled = part

    if phase3:
        idx_variant = None
        for idx, part in enumerate(relative):
            if part.upper() in VARIANTS:
                idx_variant = idx
                break
        if idx_variant is not None:
            after_variant = list(relative[idx_variant + 1:])
            named = [p for p in after_variant if not re.fullmatch(r"seed[_-]?\d+", p, re.I)]
            for candidate in named:
                low = candidate.lower()
                if low in {"ridge_ar", "persistence_t1", "persistence_t24"}:
                    run_tag = candidate
                    break
            if run_tag is None:
                for candidate in named:
                    if candidate not in {"strict", "filled", "era5_oracle", "weather_lstm"}:
                        run_tag = candidate
                        break
        if run_tag is None:
            run_tag = "main"
        if run_tag in {"persistence_t1", "persistence_t24"}:
            meteo_mode = "not_applicable"
    elif run_tag is None:
        if "ablations" in lower_parts:
            for idx, part in enumerate(lower_parts):
                if part == "ablations" and idx + 1 < len(relative):
                    run_tag = relative[idx + 1]
                    break
        elif "smoke" in lower_parts:
            smoke_idx = lower_parts.index("smoke")
            run_tag = "_".join(relative[smoke_idx:])
        else:
            run_tag = "main"

    graph_mode = (
        config.get("graph_mode")
        or architecture.get("graph_mode")
        or run_log.get("graph_mode")
    )
    graph_text = str(graph_mode or "").lower()
    if not graph_text:
        for part in lower_parts:
            if part in {"dynamic", "static", "none", "nograph"}:
                graph_text = "none" if part == "nograph" else part
                break
    if not graph_text:
        graph_text = "unknown"

    flag_values = [
        config.get("mask_offline_sources"),
        architecture.get("mask_offline_sources"),
        config.get("mask_offline_source"),
        run_tag,
        "_".join(relative).lower(),
    ]
    srcmask = "true" if any(
        (value is True)
        or ("srcmask" in str(value).lower())
        or ("mask_offline" in str(value).lower())
        for value in flag_values
    ) else "false"

    splitclk = "true" if any(
        (architecture.get("split_clocks") is True)
        or (config.get("split_clocks") is True)
        or ("splitclk" in str(value).lower())
        for value in (
            architecture,
            config,
            run_tag,
            "_".join(relative).lower(),
        )
    ) else "false"

    resid = "true" if any(
        (architecture.get("residual_head") is True)
        or (config.get("residual_head") is True)
        or ("resid" in str(value).lower())
        for value in (
            architecture,
            config,
            run_tag,
            "_".join(relative).lower(),
        )
    ) else "false"

    return {
        "variant": variant,
        "run_tag": str(run_tag),
        "graph_mode": graph_text,
        "srcmask": srcmask,
        "splitclk": splitclk,
        "resid": resid,
        "meteo_mode": meteo_mode,
        "strict_filled": strict_filled,
        "seed": seed,
        "config": config,
        "run_log": run_log,
    }


def _candidate_run_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    candidates: set[Path] = set()
    for path in root.rglob("*"):
        if not path.is_dir():
            continue
        if "report_data" in path.parts:
            continue
        if any(part in {"consolidated", "figures"} for part in path.parts):
            continue
        if not any((path / name).is_file() for name in RUN_ARTIFACTS):
            continue
        variant = _infer_variant(path)
        if variant not in VARIANTS:
            continue
        candidates.add(path)
    return sorted(candidates)


def _metrics_from_csv(path: Path) -> tuple[dict[str, float | None], list[dict[str, Any]], float | None]:
    rows = _read_csv(path)
    metrics: dict[str, float | None] = {}
    station_rows: list[dict[str, Any]] = []
    station_r2: list[float] = []
    valid_cells: float | None = None
    for row in rows:
        scope = str(row.get("scope", "")).strip()
        subset = str(row.get("subset", "")).strip()
        horizon = str(row.get("horizon_step", "")).strip()
        station = str(row.get("station_id", "")).strip()
        if scope == "overall" and subset == "all_valid":
            metrics["masked_mae"] = _number(row.get("mae_ug_m3"))
            metrics["masked_rmse"] = _number(row.get("rmse_ug_m3"))
            metrics["overall_r2"] = _number(row.get("r2"))
            valid_cells = _number(row.get("count"))
        if scope == "horizon" and horizon:
            key = f"h{int(float(horizon))}"
            metrics[f"horizon_mae_{key}"] = _number(row.get("mae_ug_m3"))
        if scope == "station" and station:
            r2 = _number(row.get("r2"))
            mae = _number(row.get("mae_ug_m3"))
            rmse = _number(row.get("rmse_ug_m3"))
            count = _number(row.get("count"))
            station_rows.append({
                "station_id": station,
                "masked_mae": mae,
                "masked_rmse": rmse,
                "r2": r2,
                "count": count,
            })
            if r2 is not None:
                station_r2.append(r2)
    station_median_r2 = float(statistics.median(station_r2)) if station_r2 else None
    return metrics, station_rows, station_median_r2,  # type: ignore[return-value]


def _metrics_for_run(run_dir: Path) -> tuple[dict[str, float | None], str, float | None, list[dict[str, Any]]]:
    metrics_json = run_dir / "metrics.json"
    if metrics_json.is_file():
        raw = _read_json(metrics_json)
        output: dict[str, float | None] = {}
        for key in METRIC_COLUMNS:
            if key == "per_horizon_mae":
                continue
            output[key] = _number(raw.get(key))
        per_horizon = raw.get("per_horizon_mae", {})
        if isinstance(per_horizon, dict):
            for key, value in per_horizon.items():
                match = re.match(r"(\d+)h?", str(key))
                if match:
                    output[f"horizon_mae_h{int(match.group(1))}"] = _number(value)
        station_median_r2 = None
        station_rows: list[dict[str, Any]] = []
        csv_metrics, csv_stations, csv_station_median = _metrics_from_csv(run_dir / "metrics.csv")
        if csv_stations:
            station_rows = csv_stations
            station_median_r2 = csv_station_median
        return output, "metrics.json", station_median_r2, station_rows

    csv_path = run_dir / "metrics.csv"
    if csv_path.is_file():
        output, stations, station_median = _metrics_from_csv(csv_path)
        return output, "metrics.csv", station_median, stations

    extra = _read_json(run_dir / "extra_metrics.json")
    if extra:
        return (
            {key: _number(extra.get(key)) for key in METRIC_COLUMNS if key != "per_horizon_mae"},
            "extra_metrics.json",
            None,
            [],
        )
    return {}, "missing", None, []


def _main() -> None:
    output_dir = RESULTS_DIR / "report_data"
    output_dir.mkdir(parents=True, exist_ok=True)

    old_root = PROJECT_ROOT / "results_old"
    new_root = PROJECT_ROOT / "results_new"
    inventory: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    epoch_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    hyper_rows: list[dict[str, Any]] = []
    station_rows: list[dict[str, Any]] = []

    warnings: list[str] = []
    seen_run_keys: dict[tuple[Any, ...], str] = {}

    for source_name, root in (("old", old_root), ("new", new_root)):
        for run_dir in _candidate_run_dirs(root):
            identity = _run_identity(root, run_dir)
            variant = identity["variant"]
            if variant not in VARIANTS:
                continue

            config = identity["config"]
            run_log = identity["run_log"]
            run_time = _read_json(run_dir / "run_time.json")
            metrics, metrics_source, station_median_r2, per_station = _metrics_for_run(run_dir)

            has_metrics = (run_dir / "metrics.json").is_file() or (run_dir / "metrics.csv").is_file()
            has_history = (run_dir / "history.csv").is_file()
            has_loss = (run_dir / "loss_curves.csv").is_file()
            has_runtime = (run_dir / "run_time.json").is_file()
            if has_metrics and (identity["seed"] is not None or identity["run_tag"] not in {"persistence_t1", "persistence_t24", "ridge_ar"}):
                status = "complete" if (has_history or has_loss) else "incomplete"
            elif has_metrics:
                status = "complete"
            else:
                status = "incomplete"

            git_hash = (
                run_log.get("git_commit_hash")
                or run_log.get("git_commit")
                or config.get("git_commit")
                or ""
            )
            timestamp = run_log.get("timestamp_utc") or run_log.get("timestamp") or ""
            inventory_row = {
                "source_root": source_name,
                "path": str(run_dir.relative_to(root)),
                "variant": variant,
                "run_tag": identity["run_tag"],
                "graph_mode": identity["graph_mode"],
                "srcmask": identity["srcmask"],
                "splitclk": identity["splitclk"],
                "resid": identity["resid"],
                "meteo_mode": identity["meteo_mode"],
                "seed": "" if identity["seed"] is None else identity["seed"],
                "strict_filled": identity["strict_filled"],
                "has_metrics_json": str((run_dir / "metrics.json").is_file()).lower(),
                "has_history_csv": str(has_history).lower(),
                "has_run_time_json": str(has_runtime).lower(),
                "status": status,
                "git_hash": git_hash,
                "timestamp": timestamp,
            }
            inventory.append(inventory_row)

            duplicate_key = (
                source_name,
                variant,
                identity["run_tag"],
                identity["meteo_mode"],
                identity["strict_filled"],
                identity["seed"],
                identity["graph_mode"],
                identity["srcmask"],
                identity["splitclk"],
                identity["resid"],
            )
            if duplicate_key in seen_run_keys:
                warnings.append(
                    f"Duplicate run key {duplicate_key!r}: {seen_run_keys[duplicate_key]} and {run_dir}"
                )
            else:
                seen_run_keys[duplicate_key] = str(run_dir)

            metric_row: dict[str, Any] = {
                "source_root": source_name,
                "path": str(run_dir.relative_to(root)),
                "variant": variant,
                "run_tag": identity["run_tag"],
                "graph_mode": identity["graph_mode"],
                "meteo_mode": identity["meteo_mode"],
                "seed": "" if identity["seed"] is None else identity["seed"],
                "strict_filled": identity["strict_filled"],
                "metrics_source": metrics_source,
                "temporal_median_r2_metrics_json": metrics.get("temporal_median_r2"),
                "temporal_median_r2_station_median_csv": station_median_r2,
            }
            for key in (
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
            ):
                metric_row[key] = metrics.get(key)
            for horizon in (1, 6, 12, 24):
                metric_row[f"h{horizon}"] = metrics.get(f"horizon_mae_h{horizon}")
            metrics_rows.append(metric_row)

            valid_cells = _number(metrics.get("valid_cells"))
            strict_persistence = (
                identity["run_tag"] in {"persistence_t1", "persistence_t24"}
                and identity["strict_filled"] == "strict"
            )
            if valid_cells is not None and valid_cells != EXPECTED_VALID_CELLS and not strict_persistence:
                warnings.append(
                    f"valid_cells={valid_cells:g} != {EXPECTED_VALID_CELLS} "
                    f"in {source_name}:{run_dir.relative_to(root)}"
                )

            history_path = run_dir / "history.csv"
            if not history_path.is_file():
                history_path = run_dir / "loss_curves.csv"
            for row in _read_csv(history_path):
                epoch_rows.append({
                    "source_root": source_name,
                    "path": str(run_dir.relative_to(root)),
                    "variant": variant,
                    "run_tag": identity["run_tag"],
                    "graph_mode": identity["graph_mode"],
                    "meteo_mode": identity["meteo_mode"],
                    "seed": "" if identity["seed"] is None else identity["seed"],
                    "strict_filled": identity["strict_filled"],
                    "epoch": row.get("epoch"),
                    "train_loss": row.get("train_loss") or row.get("train_forecast_loss"),
                    "val_loss": row.get("val_loss") or row.get("val_forecast_loss"),
                    "lr": row.get("lr") or row.get("learning_rate"),
                    "seconds": row.get("seconds") or row.get("epoch_seconds"),
                })

            config_flat: dict[str, Any] = {}
            _flatten("", config, config_flat)
            hyper_row: dict[str, Any] = {
                "source_root": source_name,
                "path": str(run_dir.relative_to(root)),
                "variant": variant,
                "run_tag": identity["run_tag"],
                "graph_mode": identity["graph_mode"],
                "meteo_mode": identity["meteo_mode"],
                "seed": "" if identity["seed"] is None else identity["seed"],
            }
            for key, value in config_flat.items():
                safe = re.sub(r"[^A-Za-z0-9_]+", "_", key).strip("_")
                hyper_row[f"config_{safe}"] = value
            for key in (
                "gat_hidden", "gat_out", "gru_hidden", "lstm_hidden", "dropout",
                "batch_size", "learning_rate", "weight_decay", "patience",
                "epochs_requested", "in_channels", "input_steps", "prediction_horizon",
                "grad_clip", "huber_delta", "loss_name", "use_graph",
                "use_future_meteo", "use_weather_lstm", "mask_offline_sources",
                "split_clocks", "residual_head",
            ):
                if key not in hyper_row:
                    value = config_flat.get(key)
                    if value is None:
                        value = config_flat.get(f"architecture.{key}")
                    if value is None:
                        value = config_flat.get(f"hyperparameters.{key}")
                    hyper_row[key] = value
            hyper_rows.append(hyper_row)

            fit_seconds = _number(run_time.get("fit_seconds"))
            inference_seconds = _number(run_time.get("inference_seconds"))
            if fit_seconds is not None or inference_seconds is not None:
                wall_clock = (fit_seconds or 0.0) + (inference_seconds or 0.0)
            else:
                wall_clock = (
                    run_time.get("seconds")
                    or run_time.get("wall_clock_seconds")
                    or run_log.get("seconds")
                    or config.get("training_seconds")
                )
            if isinstance(wall_clock, dict):
                wall_clock = wall_clock.get("seconds")
            epochs_run = (
                run_time.get("epochs_run")
                or run_log.get("epochs_run")
                or config.get("completed_epochs")
            )
            if epochs_run is None:
                history_rows = _read_csv(history_path)
                epochs_run = len(history_rows) if history_rows else None
            best_epoch = (
                run_time.get("best_epoch")
                or run_log.get("best_epoch")
                or config.get("best_epoch")
            )
            best_val = (
                run_time.get("best_val_loss")
                or run_time.get("best_validation_loss")
                or config.get("best_validation_loss")
            )
            runtime_rows.append({
                "source_root": source_name,
                "path": str(run_dir.relative_to(root)),
                "variant": variant,
                "run_tag": identity["run_tag"],
                "graph_mode": identity["graph_mode"],
                "meteo_mode": identity["meteo_mode"],
                "seed": "" if identity["seed"] is None else identity["seed"],
                "strict_filled": identity["strict_filled"],
                "wall_clock_seconds": wall_clock,
                "epochs_run": epochs_run,
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
            })

            for station in per_station:
                station_rows.append({
                    "source_root": source_name,
                    "path": str(run_dir.relative_to(root)),
                    "variant": variant,
                    "run_tag": identity["run_tag"],
                    "graph_mode": identity["graph_mode"],
                    "meteo_mode": identity["meteo_mode"],
                    "seed": "" if identity["seed"] is None else identity["seed"],
                    "station_id": station["station_id"],
                    "masked_mae": station["masked_mae"],
                    "masked_rmse": station["masked_rmse"],
                    "r2": station["r2"],
                    "count": station["count"],
                })

    inventory_fields = [
        "source_root", "path", "variant", "run_tag", "graph_mode", "srcmask",
        "splitclk", "resid", "meteo_mode", "seed", "strict_filled",
        "has_metrics_json", "has_history_csv", "has_run_time_json",
        "status", "git_hash", "timestamp",
    ]
    _write_csv(output_dir / "inventory.csv", inventory_fields, inventory)

    summary_counts: defaultdict[tuple[str, str, str], set[int]] = defaultdict(set)
    for row in inventory:
        key = (row["variant"], row["run_tag"], row["meteo_mode"])
        summary_counts[key]
        if row["seed"] != "":
            summary_counts[key].add(int(row["seed"]))
    print("Run count summary (variant, run_tag, meteo_mode, seed_count):")
    for key in sorted(summary_counts):
        print(f"{key[0]}, {key[1]}, {key[2]}, {len(summary_counts[key])}")

    metric_fields = [
        "source_root", "path", "variant", "run_tag", "graph_mode", "meteo_mode",
        "seed", "strict_filled", "metrics_source",
        "masked_mae", "masked_rmse", "nmae", "smape", "ioa", "overall_r2",
        "spatial_median_r2", "temporal_median_r2",
        "temporal_median_r2_metrics_json", "temporal_median_r2_station_median_csv",
        "mae_gt35", "mae_gtp90", "h1", "h6", "h12", "h24", "valid_cells",
    ]
    _write_csv(output_dir / "metrics_all_runs.csv", metric_fields, metrics_rows)

    summary_groups: defaultdict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    metric_names = (
        "masked_mae", "masked_rmse", "nmae", "smape", "ioa", "overall_r2",
        "spatial_median_r2", "temporal_median_r2", "mae_gt35", "mae_gtp90",
        "h1", "h6", "h12", "h24", "valid_cells",
    )
    for row in metrics_rows:
        key = (row["source_root"], row["variant"], row["run_tag"], row["meteo_mode"])
        summary_groups[key].append(row)

    summary_rows: list[dict[str, Any]] = []
    for key, rows in sorted(summary_groups.items()):
        seeded = [row["seed"] for row in rows if row["seed"] != ""]
        deterministic = not bool(seeded)
        for metric in metric_names:
            values = [v for v in (_number(row.get(metric)) for row in rows) if v is not None]
            mean = float(statistics.mean(values)) if values else None
            sd = float(statistics.stdev(values)) if len(values) > 1 and not deterministic else None
            summary_rows.append({
                "source_root": key[0],
                "variant": key[1],
                "run_tag": key[2],
                "meteo_mode": key[3],
                "metric": metric,
                "n_seeds": len(set(seeded)) if seeded else 1,
                "mean": mean,
                "sample_sd": sd,
            })
            if seeded and len(set(seeded)) != 3:
                warnings.append(
                    f"n_seeds={len(set(seeded))} != 3 for "
                    f"{key[0]}/{key[1]}/{key[2]}/{key[3]}"
                )
    summary_fields = [
        "source_root", "variant", "run_tag", "meteo_mode", "metric",
        "n_seeds", "mean", "sample_sd",
    ]
    _write_csv(output_dir / "summary_mean_sd.csv", summary_fields, summary_rows)

    epoch_fields = [
        "source_root", "path", "variant", "run_tag", "graph_mode", "meteo_mode",
        "seed", "strict_filled", "epoch", "train_loss", "val_loss", "lr", "seconds",
    ]
    _write_csv(output_dir / "epochs_all_runs.csv", epoch_fields, epoch_rows)

    runtime_fields = [
        "source_root", "path", "variant", "run_tag", "graph_mode", "meteo_mode",
        "seed", "strict_filled", "wall_clock_seconds", "epochs_run", "best_epoch",
        "best_val_loss",
    ]
    _write_csv(output_dir / "run_times.csv", runtime_fields, runtime_rows)

    all_hyper_keys: list[str] = []
    for row in hyper_rows:
        for key in row:
            if key not in all_hyper_keys:
                all_hyper_keys.append(key)
    hyper_fields = all_hyper_keys
    _write_csv(output_dir / "hyperparameters.csv", hyper_fields, hyper_rows)

    station_fields = [
        "source_root", "path", "variant", "run_tag", "graph_mode", "meteo_mode",
        "seed", "station_id", "masked_mae", "masked_rmse", "r2", "count",
    ]
    _write_csv(output_dir / "per_station_metrics.csv", station_fields, station_rows)

    hyper_groups: defaultdict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in hyper_rows:
        key = (row["source_root"], row["variant"], row["run_tag"], row["meteo_mode"])
        hyper_groups[key].append(row)
    comparison_keys = (
        "batch_size", "learning_rate", "weight_decay", "patience",
        "epochs_requested", "gat_hidden", "gat_out", "gru_hidden",
        "lstm_hidden", "dropout", "grad_clip", "huber_delta", "loss_name",
        "in_channels", "input_steps", "prediction_horizon", "use_graph",
        "use_future_meteo", "use_weather_lstm", "mask_offline_sources",
        "split_clocks", "residual_head",
    )
    for key, rows in sorted(hyper_groups.items()):
        for field in comparison_keys:
            values = []
            for row in rows:
                value = row.get(field)
                if value is None:
                    value = row.get(f"config_{field}")
                if value is not None:
                    values.append(json.dumps(value, sort_keys=True))
            if len(set(values)) > 1:
                warnings.append(
                    f"Mismatched hyperparameter {field} within "
                    f"{key[0]}/{key[1]}/{key[2]}/{key[3]}: {sorted(set(values))}"
                )

    dataset_rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        folder = {
            "A": "data_A_baseline",
            "B": "data_B_log_transform",
            "C": "data_C_clipped_log_transform",
            "D": "data_D_zero_filled_masked",
            "F": "data_F_diurnal_wind_uv",
        }[variant]
        metadata = _read_json(PROJECT_ROOT / "data" / "processed" / folder / "metadata.json")
        split = metadata.get("split", {})
        counts = split.get("counts_hours", {})
        window_counts = split.get("window_sample_counts", {})
        features = metadata.get("features", {})
        names = features.get("names", [])
        pm = metadata.get("pm25_transform") or metadata.get("pm25", {}).get("transform", {})
        val_valid_cells: int | None = None
        mask_path = PROJECT_ROOT / "data" / "processed" / folder / "validation" / "M_mask.npy"
        if mask_path.is_file():
            mask = np.load(mask_path, mmap_mode="r")
            val_valid_cells = int(mask.sum())
        dataset_rows.append({
            "variant": variant,
            "folder": folder,
            "description": metadata.get("description", ""),
            "channels": int(len(names)) if names else (11 if variant == "F" else 7),
            "channel_names": "|".join(names),
            "nodes": int(features.get("shape_per_hour", [None, None])[0]) if isinstance(features.get("shape_per_hour"), list) else "",
            "train_hours": counts.get("train"),
            "validation_hours": counts.get("validation"),
            "train_windows": window_counts.get("train"),
            "validation_windows": window_counts.get("validation"),
            "validation_valid_cells": val_valid_cells,
            "transform": pm.get("transform"),
            "clip_upper": pm.get("clip_upper"),
            "transform_mean": pm.get("mean"),
            "transform_std": pm.get("std"),
        })
    dataset_fields = [
        "variant", "folder", "description", "channels", "channel_names", "nodes",
        "train_hours", "validation_hours", "train_windows", "validation_windows",
        "validation_valid_cells", "transform", "clip_upper", "transform_mean",
        "transform_std",
    ]
    _write_csv(output_dir / "dataset_info.csv", dataset_fields, dataset_rows)

    missing_lines = []
    for row in inventory:
        if row["status"] == "incomplete":
            missing_lines.append(
                f"INCOMPLETE {row['source_root']}/{row['path']}: "
                f"metrics={row['has_metrics_json']} history={row['has_history_csv']} "
                f"runtime={row['has_run_time_json']}"
            )

    readme = [
        "REPORT DATA README",
        "",
        "Source scope",
        "- This export reads results_old and results_new only. It does not discover or export test-split predictions.",
        "- Dataset metadata is read from A-F folders; validation M_mask may be loaded for validation valid-cell counts.",
        "- .pt checkpoints, validation_predictions.csv, and figures are excluded.",
        "",
        "inventory.csv",
        "- One row per discovered run folder. source_root is old/new. path is relative to that source root.",
        "- srcmask/splitclk/resid are inferred from config and run_tag/path.",
        "- status=complete requires metrics plus epoch history for seeded/neural runs; deterministic baselines require metrics.",
        "",
        "metrics_all_runs.csv",
        "- metrics_source is metrics.json, metrics.csv, extra_metrics.json, or missing.",
        "- masked_mae is the masked overall MAE; masked_rmse is masked overall RMSE.",
        "- h1, h6, h12, h24 are per-horizon masked MAE columns.",
        "- temporal_median_r2_metrics_json is the median over valid horizon-station R2 values from masked_validation_metrics.",
        "- temporal_median_r2_station_median_csv is the median of station-level R2 rows in metrics.csv.",
        "- The station-median and metrics.json temporal R2 definitions are different: station-median uses one R2 per station (median across stations); metrics.json temporal_median_r2 is the median across all valid (horizon, station) temporal R2 series.",
        "- spatial_median_r2 is the median of within-window across-station R2 values.",
        "",
        "summary_mean_sd.csv",
        "- Rows are grouped by source_root, variant, run_tag, meteo_mode, and metric.",
        "- n_seeds is the distinct seed count. deterministic baselines have n=1 and sample_sd blank.",
        "- sample_sd is sample standard deviation with ddof=1.",
        "",
        "epochs_all_runs.csv",
        "- Prefers history.csv and otherwise loss_curves.csv.",
        "- lr uses lr or learning_rate; seconds uses seconds or epoch_seconds when available.",
        "",
        "run_times.csv",
        "- wall_clock_seconds comes from run_time.json/run_log.json/config training_seconds.",
        "- epochs_run and best_epoch/best_val_loss come from the best available run artifact.",
        "",
        "hyperparameters.csv",
        "- Config values are flattened and retained under config_<flattened-key> plus common hyperparameter columns.",
        "",
        "per_station_metrics.csv",
        "- station_id rows, masked MAE/RMSE/R2/count from metrics.csv scope=station, subset=all_valid.",
        "",
        "dataset_info.csv",
        "- Metadata channels/names; train/validation sizes and PM2.5 transform statistics.",
        "- validation_valid_cells is computed only by loading validation M_mask.npy; test arrays are never read.",
        "",
        "Warnings",
    ]
    for warning in warnings:
        print("WARN:", warning)
        readme.append(warning)
    if missing_lines:
        readme.extend(["", "Incomplete or missing runs"])
        readme.extend(missing_lines)
    (output_dir / "README_report_data.txt").write_text(
        "\n".join(readme) + "\n",
        encoding="utf-8",
    )

    print(f"Exported report data to {output_dir}")


if __name__ == "__main__":
    _main()
