import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine.metrics_extra import (
    bootstrap_overall,
    bootstrap_spatial_r2,
    metric_values,
    seed_mean_std,
    skill_scores,
    spatial_r2_rows,
    spatial_r2_summary,
)

RESULT_ROOTS = (PROJECT_ROOT / "results" / "phase2", PROJECT_ROOT / "results" / "phase2_weather")
RAW_PATH = PROJECT_ROOT / "data" / "processed" / "stages" / "stage1_raw_pre_test.csv"
WEATHER_ORACLE = "oracle future weather (ERA5 actuals)"
WEATHER_LSTM = "predicted future weather (weather LSTM)"


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty report: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_persistence_values(frame: pd.DataFrame, raw: pd.DataFrame) -> np.ndarray:
    output = np.full(len(frame), np.nan, dtype=np.float64)
    raw = raw.copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw["station_id"] = raw["station_id"].astype(str)
    raw["pm25"] = pd.to_numeric(raw["pm25"], errors="coerce")
    frame_times = pd.to_datetime(frame["timestamp_utc"], utc=True)
    origins = frame_times - pd.to_timedelta(frame["horizon_step"].astype(int), unit="h")
    for station_id, positions in frame.groupby("station_id", sort=False).indices.items():
        station = raw.loc[raw["station_id"] == str(station_id)]
        station = station.loc[np.isfinite(station["pm25"])].sort_values("timestamp")
        if station.empty:
            continue
        observed_times = station["timestamp"].astype("int64").to_numpy()
        observed_values = station["pm25"].to_numpy(dtype=np.float64)
        origin_ns = origins.iloc[positions].astype("int64").to_numpy()
        latest = np.searchsorted(observed_times, origin_ns, side="right") - 1
        available = latest >= 0
        values = np.full(len(positions), np.nan, dtype=np.float64)
        values[available] = observed_values[latest[available]]
        output[np.asarray(positions, dtype=np.int64)] = values
    return output


def _append_metric(
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    method: str,
    baseline_name: str,
    scope: str,
    scope_value: str,
    result: dict[str, float | int],
) -> None:
    for metric_name in ("mae", "rmse", "r2", "nmae"):
        rows.append(
            {
                **metadata,
                "method": method,
                "baseline": baseline_name,
                "scope": scope,
                "scope_value": scope_value,
                "n": result["n"],
                "metric": metric_name,
                "value": result[metric_name],
                "q25": "",
                "q75": "",
                "fraction_excluded": "",
            }
        )


def _scope_masks(frame: pd.DataFrame) -> list[tuple[str, str, np.ndarray]]:
    size = len(frame)
    all_rows = np.ones(size, dtype=bool)
    scopes: list[tuple[str, str, np.ndarray]] = [("overall", "", all_rows)]
    for station_id in sorted(frame["station_id"].astype(str).unique()):
        scopes.append(
            ("station", station_id, frame["station_id"].astype(str).to_numpy() == station_id)
        )
    horizons = frame["horizon_step"].astype(int).to_numpy()
    for step in sorted(np.unique(horizons)):
        scopes.append(("horizon", str(step), horizons == step))
    for label, start, end in (("1-6", 1, 6), ("7-12", 7, 12), ("13-24", 13, 24)):
        scopes.append(("horizon_group", label, (horizons >= start) & (horizons <= end)))
    months = pd.to_datetime(frame["timestamp_utc"], utc=True).dt.strftime("%Y-%m").to_numpy()
    for month in sorted(np.unique(months)):
        scopes.append(("month", str(month), months == month))
    return scopes


def _spatial_metrics(
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    method: str,
    baseline_name: str,
    frame: pd.DataFrame,
    prediction: np.ndarray,
    valid: np.ndarray,
    bootstrap_replicates: int,
    seed: int,
) -> list[dict[str, Any]]:
    timestamps = frame["timestamp_utc"].astype(str).to_numpy()
    horizons = frame["horizon_step"].astype(int).to_numpy()
    station_ids = frame["station_id"].astype(str).to_numpy()
    bootstrap_rows: list[dict[str, Any]] = []
    for minimum_stations in (3, 4):
        spatial_rows = spatial_r2_rows(
            frame["target_ug_m3"].to_numpy(dtype=np.float64),
            prediction,
            valid,
            timestamps,
            horizons,
            station_ids,
            minimum_stations,
        )
        candidate_pairs = len(
            {
                (timestamp, int(step))
                for timestamp, step, is_valid in zip(timestamps, horizons, valid)
                if is_valid
            }
        )
        candidate_day_values = np.asarray(
            sorted(
                {
                    timestamp[:10]
                    for timestamp, step, is_valid in zip(
                        timestamps, horizons, valid
                    )
                    if is_valid
                }
            ),
            dtype="datetime64[D]",
        )
        pair_days = np.asarray(
            [
                timestamp[:10]
                for timestamp, step in sorted(
                    {
                        (timestamp, int(step))
                        for timestamp, step, is_valid in zip(
                            timestamps, horizons, valid
                        )
                        if is_valid
                    }
                )
            ],
            dtype="datetime64[D]",
        )
        summary = spatial_r2_summary(spatial_rows, candidate_pairs)
        spatial_bootstrap = bootstrap_spatial_r2(
            spatial_rows,
            pair_days if pair_days.size else candidate_day_values,
            minimum_stations,
            resamples=bootstrap_replicates,
            seed=seed,
        )
        for result in spatial_bootstrap:
            bootstrap_rows.append(
                {
                    **result,
                    **metadata,
                    "method": f"{method} {result['method']}",
                    "scope": f"spatial_min_{minimum_stations}",
                    "scope_value": "all_horizons",
                }
            )
        for metric_name in ("median", "q25", "q75"):
            rows.append(
                {
                    **metadata,
                    "method": method,
                    "baseline": baseline_name,
                    "scope": f"spatial_min_{minimum_stations}",
                    "scope_value": "all_horizons",
                    "n": summary["pairs_used"],
                    "metric": metric_name,
                    "value": summary[metric_name],
                    "q25": summary["q25"],
                    "q75": summary["q75"],
                    "fraction_excluded": summary["fraction_excluded"],
                }
            )
        for step in range(1, 25):
            selected = [row["r2"] for row in spatial_rows if row["horizon_step"] == step]
            rows.append(
                {
                    **metadata,
                    "method": method,
                    "baseline": baseline_name,
                    "scope": f"spatial_min_{minimum_stations}_by_horizon",
                    "scope_value": str(step),
                    "n": len(selected),
                    "metric": "median",
                    "value": float(np.median(selected)) if selected else float("nan"),
                    "q25": float(np.quantile(selected, 0.25)) if selected else float("nan"),
                    "q75": float(np.quantile(selected, 0.75)) if selected else float("nan"),
                    "fraction_excluded": (
                        1.0 - len(selected) / len(
                            {
                                (timestamp, int(horizon))
                                for timestamp, horizon, is_valid in zip(
                                    timestamps, horizons, valid
                                )
                                if is_valid and int(horizon) == step
                            }
                        )
                        if any(is_valid and int(horizon) == step for horizon, is_valid in zip(horizons, valid))
                        else float("nan")
                    ),
                }
            )
    return bootstrap_rows


def calculate_run(
    run_dir: Path,
    config: dict[str, Any],
    raw: pd.DataFrame,
    bootstrap_replicates: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prediction_path = run_dir / "validation_predictions.csv"
    frame = pd.read_csv(
        prediction_path,
        usecols=(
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
        ),
    )
    if set(frame["split"]) != {"validation"}:
        raise ValueError(f"Non-validation rows found in {prediction_path}")
    frame["station_id"] = frame["station_id"].astype(str)
    frame["horizon_step"] = frame["horizon_step"].astype(int)
    target = frame["target_ug_m3"].to_numpy(dtype=np.float64)
    valid = (
        (frame["target_valid"].to_numpy(dtype=np.int8) == 1)
        & np.isfinite(target)
    )
    methods = {
        "model": frame["prediction_ug_m3"].to_numpy(dtype=np.float64),
        "same_hour_yesterday": frame["same_hour_yesterday_ug_m3"].to_numpy(dtype=np.float64),
        "last_observed_persistence": load_persistence_values(frame, raw),
    }
    baselines = {
        "same_hour_yesterday_observed": methods["same_hour_yesterday"],
        "last_observed_persistence": methods["last_observed_persistence"],
    }
    metadata = {
        "variant": str(config["variant"]),
        "ablation": str(config.get("ablation", "none")),
        "weather_mode": str(config["weather_mode"]),
        "seed": int(config["seed"]),
        "split": "validation",
    }
    rows: list[dict[str, Any]] = []
    scopes = _scope_masks(frame)
    bootstrap_rows: list[dict[str, Any]] = []
    for method, prediction in methods.items():
        for scope, scope_value, scope_mask in scopes:
            method_valid = valid & np.isfinite(prediction) & scope_mask
            result = metric_values(target, prediction, method_valid)
            _append_metric(rows, metadata, method, "", scope, scope_value, result)
        station_results = [
            metric_values(
                target,
                prediction,
                valid
                & np.isfinite(prediction)
                & (frame["station_id"].astype(str).to_numpy() == station_id),
            )
            for station_id in sorted(frame["station_id"].astype(str).unique())
        ]
        station_r2 = np.asarray(
            [result["r2"] for result in station_results], dtype=np.float64
        )
        finite_station_r2 = station_r2[np.isfinite(station_r2)]
        for statistic, value in (
            ("median", np.median(finite_station_r2) if finite_station_r2.size else np.nan),
            ("minimum", np.min(finite_station_r2) if finite_station_r2.size else np.nan),
            ("maximum", np.max(finite_station_r2) if finite_station_r2.size else np.nan),
        ):
            rows.append(
                {
                    **metadata,
                    "method": method,
                    "baseline": "",
                    "scope": "temporal_station_r2_summary",
                    "scope_value": statistic,
                    "n": int(finite_station_r2.size),
                    "metric": "r2",
                    "value": float(value),
                    "q25": "",
                    "q75": "",
                    "fraction_excluded": "",
                }
            )
        for station_id in sorted(frame["station_id"].astype(str).unique()):
            station_mask = frame["station_id"].astype(str).to_numpy() == station_id
            for step in range(1, 25):
                scope_mask = station_mask & (
                    frame["horizon_step"].to_numpy(dtype=np.int64) == step
                )
                result = metric_values(
                    target,
                    prediction,
                    valid & np.isfinite(prediction) & scope_mask,
                )
                _append_metric(
                    rows,
                    metadata,
                    method,
                    "",
                    "temporal_station_horizon",
                    f"{station_id}:{step}",
                    result,
                )

    for baseline_name, baseline in baselines.items():
        pair_mask = valid & np.isfinite(baseline)
        for scope, scope_value, scope_mask in scopes:
            skill = skill_scores(
                target,
                methods["model"],
                baseline,
                pair_mask & scope_mask,
            )
            for metric_name in ("mae_skill", "rmse_skill"):
                rows.append(
                    {
                        **metadata,
                        "method": "model",
                        "baseline": baseline_name,
                        "scope": scope,
                        "scope_value": scope_value,
                        "n": skill["n"],
                        "metric": metric_name,
                        "value": skill[metric_name],
                        "q25": "",
                        "q75": "",
                        "fraction_excluded": "",
                    }
                )

    for method, prediction in methods.items():
        method_valid = valid & np.isfinite(prediction)
        bootstrap_rows.extend(
            _spatial_metrics(
                rows,
                metadata,
                method,
                "",
                frame,
                prediction,
                method_valid,
                bootstrap_replicates,
                int(config["seed"]),
            )
        )

    timestamps = pd.to_datetime(frame["timestamp_utc"], utc=True).to_numpy()
    for scope, scope_value, scope_mask in scopes:
        selected = np.flatnonzero(scope_mask)
        selected_timestamps = timestamps[selected]
        scope_bootstrap = bootstrap_overall(
            target[selected],
            {"model": methods["model"][selected]},
            valid[selected],
            selected_timestamps,
            {name: prediction[selected] for name, prediction in baselines.items()},
            resamples=bootstrap_replicates,
            seed=int(config["seed"]),
        )
        for row in scope_bootstrap:
            row.update({**metadata, "scope": scope, "scope_value": scope_value})
        bootstrap_rows.extend(scope_bootstrap)
    return rows, bootstrap_rows


def add_seed_aggregates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    group_keys = (
        "variant",
        "ablation",
        "weather_mode",
        "split",
        "method",
        "baseline",
        "scope",
        "scope_value",
        "metric",
    )
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in group_keys)].append(row)
    aggregates: list[dict[str, Any]] = []
    for key, values in grouped.items():
        mean, std = seed_mean_std([float(row["value"]) for row in values])
        template = dict(zip(group_keys, key))
        counts = [int(row["n"]) for row in values]
        for method_name, value in (("seed_mean", mean), ("seed_std", std)):
            aggregates.append(
                {
                    **template,
                    "seed": "42,43,44",
                    "n": int(round(float(np.mean(counts)))) if counts else 0,
                    "metric": template["metric"],
                    "value": value,
                    "q25": float(
                        np.mean(
                            [
                                float(row["q25"])
                                for row in values
                                if str(row.get("q25", "")) not in {"", "nan"}
                            ]
                        )
                    )
                    if any(str(row.get("q25", "")) not in {"", "nan"} for row in values)
                    else "",
                    "q75": float(
                        np.mean(
                            [
                                float(row["q75"])
                                for row in values
                                if str(row.get("q75", "")) not in {"", "nan"}
                            ]
                        )
                    )
                    if any(str(row.get("q75", "")) not in {"", "nan"} for row in values)
                    else "",
                    "fraction_excluded": float(
                        np.mean(
                            [
                                float(row["fraction_excluded"])
                                for row in values
                                if str(row.get("fraction_excluded", "")) not in {"", "nan"}
                            ]
                        )
                    )
                    if any(
                        str(row.get("fraction_excluded", "")) not in {"", "nan"}
                        for row in values
                    )
                    else "",
                    "aggregation": method_name,
                }
            )
    for row in rows:
        row["aggregation"] = "seed"
    return rows + aggregates


def write_markdown(path: Path, rows: list[dict[str, Any]], bootstrap: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(rows)
    main = frame[
        (frame["ablation"] == "none")
        & (frame["scope"] == "overall")
        & (frame["method"] == "model")
        & (frame["baseline"].fillna("") == "")
        & (frame["aggregation"].isin(["seed_mean", "seed_std"]))
    ]
    lines = [
        "# Validation-only extra metrics",
        "",
        "Weather modes are reported as **oracle future weather (ERA5 actuals)** or **predicted future weather (weather LSTM)**. No test split was read.",
        "",
        "## Definitions",
        "",
        "- MAE = mean(|y - prediction|), RMSE = sqrt(mean((y - prediction)^2)).",
        "- R² = 1 - SSE / sum((y - mean(y))²), using masked-valid targets and the mean in the same split and scope; it may be negative.",
        "- nMAE = MAE / mean(masked-valid target) for the same split and scope.",
        "- MAE and RMSE skill = 1 - model error / baseline error, evaluated on the identical paired-valid rows.",
        "- Temporal R² uses each station's full set of masked-valid forecast rows pooled across horizons; horizon and station R² are separately scoped in the CSV.",
        "- Spatial R² is computed per (target timestamp, horizon step), never averaging across horizons. Only masked-valid stations are considered; zero-variance actual values are excluded. Both minimum 3 and minimum 4 station thresholds are reported, including per-horizon medians and exclusion fractions.",
        "- Bootstrap intervals use 2,000 (or the requested number of) target-calendar-day block resamples for overall, station, horizon, horizon-group, and month scopes; all forecasts belonging to a sampled day are kept together. Intervals are percentile 95% CIs. Pooled spatial R² quantiles also receive day-block bootstrap intervals; per-horizon spatial medians are reported descriptively.",
        "- Seed means and sample standard deviations are calculated across available seeds 42, 43 and 44; incomplete seed groups remain visible at the individual-seed level.",
        "",
        "## Seed-averaged validation overall metrics",
        "",
        "| Variant | Weather mode | MAE mean ± SD | RMSE mean ± SD | R² mean ± SD | nMAE mean ± SD |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (variant, weather_mode), group in main.groupby(["variant", "weather_mode"], sort=True):
        lookup = {
            (row["metric"], row["aggregation"]): row["value"]
            for _, row in group.iterrows()
        }
        lines.append(
            "| {variant} | {weather} | {mae:.4f} ± {mae_sd:.4f} | {rmse:.4f} ± {rmse_sd:.4f} | {r2:.4f} ± {r2_sd:.4f} | {nmae:.4f} ± {nmae_sd:.4f} |".format(
                variant=variant,
                weather=weather_mode,
                mae=lookup.get(("mae", "seed_mean"), float("nan")),
                mae_sd=lookup.get(("mae", "seed_std"), float("nan")),
                rmse=lookup.get(("rmse", "seed_mean"), float("nan")),
                rmse_sd=lookup.get(("rmse", "seed_std"), float("nan")),
                r2=lookup.get(("r2", "seed_mean"), float("nan")),
                r2_sd=lookup.get(("r2", "seed_std"), float("nan")),
                nmae=lookup.get(("nmae", "seed_mean"), float("nan")),
                nmae_sd=lookup.get(("nmae", "seed_std"), float("nan")),
            )
        )
    lines.extend(
        [
            "",
            "## Overall baseline and paired-skill results",
            "",
            "| Variant | Weather mode | Baseline | MAE mean | RMSE mean | R² mean | Model MAE skill | Model RMSE skill |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    baseline_frame = frame[
        (frame["ablation"] == "none")
        & (frame["scope"] == "overall")
        & (frame["aggregation"] == "seed_mean")
    ]
    for variant, weather_mode in sorted(
        set(zip(baseline_frame["variant"], baseline_frame["weather_mode"]))
    ):
        for method, baseline_name, label in (
            ("same_hour_yesterday", "", "same-hour-yesterday (observed subset)"),
            ("last_observed_persistence", "", "last-observed persistence"),
            ("model", "same_hour_yesterday_observed", "skill vs same-hour-yesterday"),
            ("model", "last_observed_persistence", "skill vs persistence"),
        ):
            group = baseline_frame[
                (baseline_frame["variant"] == variant)
                & (baseline_frame["weather_mode"] == weather_mode)
                & (baseline_frame["method"] == method)
                & (baseline_frame["baseline"].fillna("") == baseline_name)
            ]
            if group.empty:
                continue
            values = {
                (row["metric"], row["aggregation"]): float(row["value"])
                for _, row in group.iterrows()
            }
            if label.startswith("skill"):
                lines.append(
                    f"| {variant} | {weather_mode} | {label} | — | — | — | "
                    f"{values.get(('mae_skill', 'seed_mean'), float('nan')):.4f} | "
                    f"{values.get(('rmse_skill', 'seed_mean'), float('nan')):.4f} |"
                )
            else:
                lines.append(
                    f"| {variant} | {weather_mode} | {label} | "
                    f"{values.get(('mae', 'seed_mean'), float('nan')):.4f} | "
                    f"{values.get(('rmse', 'seed_mean'), float('nan')):.4f} | "
                    f"{values.get(('r2', 'seed_mean'), float('nan')):.4f} | — | — |"
                )
    lines.extend(
        [
            "",
            "## Spatial R²",
            "",
            "Values below are means across seed-level spatial medians; the CSV retains seed-level median, 25th/75th percentiles, valid pair counts, and exclusion fractions.",
            "",
            "| Variant | Minimum valid stations | Pair R² median mean | Pair q25 mean | Pair q75 mean | Excluded fraction mean |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    spatial = frame[
        (frame["ablation"] == "none")
        & (frame["weather_mode"] == WEATHER_ORACLE)
        & (frame["method"] == "model")
        & (frame["scope"].isin(["spatial_min_3", "spatial_min_4"]))
        & (frame["scope_value"] == "all_horizons")
        & (frame["metric"] == "median")
        & (frame["aggregation"] == "seed")
    ]
    for (variant, scope), group in spatial.groupby(["variant", "scope"], sort=True):
        minimum = scope.rsplit("_", 1)[-1]
        lines.append(
            f"| {variant} | {minimum} | {group['value'].astype(float).mean():.4f} | "
            f"{group['q25'].astype(float).mean():.4f} | "
            f"{group['q75'].astype(float).mean():.4f} | "
            f"{group['fraction_excluded'].astype(float).mean():.4f} |"
        )
    lines.extend(
        [
            "",
            "The full long-format table contains overall, per-station, per-horizon, horizon-group and per-month metrics for models and both baselines, plus paired skill scores and spatial R² summaries.",
            "",
            "## Bootstrap interval coverage",
            "",
            f"Bootstrap intervals were generated for {len(bootstrap)} scope/metric/skill records. See `extra_metrics_bootstrap.csv` for the 95% intervals.",
            "",
            "## Scope and blindness",
            "",
            "Only `validation_predictions.csv` and the verified pre-test raw extract were used. No test arrays, test predictions, test metrics, or final-test runner were accessed.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report validation-only additional metrics for Phase 2 runs."
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument(
        "--markdown-only",
        action="store_true",
        help="regenerate the Markdown summary from the existing CSV outputs",
    )
    args = parser.parse_args()
    if args.bootstrap_resamples <= 0:
        parser.error("--bootstrap-resamples must be positive")
    output_dir = PROJECT_ROOT / "results" / "phase2"
    if args.markdown_only:
        metrics_path = output_dir / "extra_metrics.csv"
        bootstrap_path = output_dir / "extra_metrics_bootstrap.csv"
        if not metrics_path.is_file() or not bootstrap_path.is_file():
            raise FileNotFoundError(
                "Both existing extra metric CSV files are required for --markdown-only"
            )
        metrics_rows = pd.read_csv(metrics_path, low_memory=False).to_dict("records")
        bootstrap_rows = pd.read_csv(bootstrap_path, low_memory=False).to_dict("records")
        write_markdown(output_dir / "extra_metrics.md", metrics_rows, bootstrap_rows)
        print(f"report={output_dir / 'extra_metrics.md'}")
        return
    if not RAW_PATH.is_file():
        raise FileNotFoundError(f"Verified pre-test raw extract is missing: {RAW_PATH}")
    raw = pd.read_csv(RAW_PATH, usecols=("timestamp", "station_id", "pm25"))
    run_dirs: list[Path] = []
    for root in RESULT_ROOTS:
        if root.is_dir():
            run_dirs.extend(
                path.parent
                for path in root.rglob("validation_predictions.csv")
                if path.parent.joinpath("config.json").is_file()
            )
    collected_metrics: list[dict[str, Any]] = []
    collected_bootstrap: list[dict[str, Any]] = []
    for run_dir in sorted(set(run_dirs)):
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if config.get("run_type") not in {"main", "ablation"}:
            continue
        metrics, bootstrap = calculate_run(
            run_dir, config, raw, args.bootstrap_resamples
        )
        collected_metrics.extend(metrics)
        collected_bootstrap.extend(bootstrap)
        print(
            f"processed variant={config['variant']} ablation={config.get('ablation', 'none')} "
            f"weather={config['weather_mode']} seed={config['seed']} "
            f"validation_rows={len(metrics)}"
        )
    if not collected_metrics:
        raise RuntimeError("No complete validation runs with saved predictions were found")
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows = add_seed_aggregates(collected_metrics)
    write_rows(output_dir / "extra_metrics.csv", metrics_rows)
    write_rows(output_dir / "extra_metrics_bootstrap.csv", collected_bootstrap)
    write_markdown(
        output_dir / "extra_metrics.md", metrics_rows, collected_bootstrap
    )
    print(f"metrics={output_dir / 'extra_metrics.csv'}")
    print(f"bootstrap={output_dir / 'extra_metrics_bootstrap.csv'}")
    print(f"report={output_dir / 'extra_metrics.md'}")


if __name__ == "__main__":
    main()
