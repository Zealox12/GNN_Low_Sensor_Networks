import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.make_validation_phase2_figures import COLORS as PHASE2_COLORS
from src.engine.metrics_extra import metric_values, spatial_r2_rows, spatial_r2_summary

PHASE2_ROOT = PROJECT_ROOT / "results" / "phase2"
PHASE3_ROOT = PROJECT_ROOT / "results" / "phase3"
FIGURE_DIR = PHASE3_ROOT / "figures"
VARIANTS = ("A", "B", "C", "D", "F")
SEEDS = (42, 43, 44)
EXPECTED_CELLS = 161_835
EXPECTED_YESTERDAY_CELLS = 158_683
EXPECTED_PERSISTENCE_CELLS = 159_173
SAVED_METRIC_ATOL = 1e-5
KEY_COLUMNS = ("timestamp_utc", "station_id", "horizon_step")
MODEL_COLORS = {
    **{variant: PHASE2_COLORS[variant] for variant in ("A", "B", "C")},
    "D": "#CCBB44",
    "F": "#66CCEE",
}
BASELINE_COLORS = {
    "same_hour_yesterday": PHASE2_COLORS["same-hour-yesterday"],
    "last_observed_persistence": PHASE2_COLORS["persistence"],
}
MODEL_METHODS = {
    "mae": ("mae", "MAE (µg/m³)"),
    "rmse": ("rmse", "RMSE (µg/m³)"),
    "r2": ("r2", "R²"),
}
PREDICTION_COLUMNS = (
    "variant",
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
)


def load_run_log(variant: str, seed: int) -> dict[str, Any]:
    path = PHASE3_ROOT / variant / f"seed_{seed}" / "run_log.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Phase 3 run log: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_prediction_frame(variant: str, seed: int) -> pd.DataFrame:
    root = PHASE2_ROOT if variant in ("A", "B", "C") else PHASE3_ROOT
    path = root / variant / f"seed_{seed}" / "validation_predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing validation predictions: {path}")
    columns = list(PREDICTION_COLUMNS)
    if variant in ("A", "B", "C"):
        columns = columns[:-2]
    dtypes = {
        "variant": "string",
        "split": "string",
        "timestamp_utc": "string",
        "station_id": "string",
        "horizon_step": "int8",
        "prediction_ug_m3": "float64",
        "target_ug_m3": "float64",
        "target_valid": "int8",
        "same_hour_yesterday_ug_m3": "float64",
        "yesterday_observed": "int8",
        "last_observed_persistence_ug_m3": "float64",
        "persistence_available": "int8",
    }
    frame = pd.read_csv(
        path,
        usecols=columns,
        dtype={column: value for column, value in dtypes.items() if column in columns},
    )
    if set(frame["split"].dropna().unique()) != {"validation"}:
        raise ValueError(f"{path} contains a non-validation split")
    if set(frame["variant"].dropna().unique()) != {variant}:
        raise ValueError(f"Variant mismatch in {path}")
    frame = frame.set_index(list(KEY_COLUMNS)).sort_index()
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate validation prediction keys in {path}")
    return frame


def scores_for_prediction(
    target: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float | int]:
    return metric_values(target, prediction, valid)


def compute_extended_metrics(
    frame: pd.DataFrame,
    target: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    station_ids = frame.index.get_level_values("station_id").to_numpy(dtype=str)
    timestamps = frame.index.get_level_values("timestamp_utc").to_numpy(dtype=str)
    horizon_steps = frame.index.get_level_values("horizon_step").to_numpy(dtype=np.int64)
    station_r2 = [
        float(
            metric_values(target, prediction, valid & (station_ids == station))["r2"]
        )
        for station in np.unique(station_ids)
    ]
    finite_station_r2 = np.asarray(station_r2, dtype=np.float64)
    finite_station_r2 = finite_station_r2[np.isfinite(finite_station_r2)]
    if finite_station_r2.size == 0:
        raise ValueError("No finite station R² values for temporal summary")

    spatial_rows = spatial_r2_rows(
        target,
        prediction,
        valid,
        timestamps,
        horizon_steps,
        station_ids,
        minimum_stations=3,
    )
    candidate_pairs = len(
        pd.MultiIndex.from_arrays((timestamps, horizon_steps)).unique()
    )
    spatial = spatial_r2_summary(spatial_rows, candidate_pairs)
    overall = metric_values(target, prediction, valid)
    return {
        "spatial_r2_median_min_3_stations": float(spatial["median"]),
        "temporal_r2_station_median": float(np.median(finite_station_r2)),
        "nmae": float(overall["nmae"]),
    }


def verify_saved_metrics(
    phase2_extra: pd.DataFrame,
    variant: str,
    seed: int,
    overall: dict[str, float | int],
    extended: dict[str, float],
    run_log: dict[str, Any] | None,
) -> None:
    if variant in ("A", "B", "C"):
        base = phase2_extra.loc[
            (phase2_extra["variant"] == variant)
            & (phase2_extra["ablation"] == "none")
            & (phase2_extra["weather_mode"] == "oracle future weather (ERA5 actuals)")
            & (phase2_extra["seed"].astype(str) == str(seed))
            & (phase2_extra["split"] == "validation")
            & (phase2_extra["method"] == "model")
            & (phase2_extra["aggregation"] == "seed")
        ]
        overall_rows = base.loc[
            (base["scope"] == "overall") & (base["scope_value"].fillna("") == "")
        ]
        spatial_rows = base.loc[
            (base["scope"] == "spatial_min_3")
            & (base["scope_value"] == "all_horizons")
            & (base["metric"] == "median")
        ]
        temporal_rows = base.loc[
            (base["scope"] == "temporal_station_r2_summary")
            & (base["scope_value"] == "median")
            & (base["metric"] == "r2")
        ]
        expected = {
            metric: float(
                overall_rows.loc[overall_rows["metric"] == metric, "value"].iloc[0]
            )
            for metric in ("mae", "rmse", "r2", "nmae")
        }
        expected["spatial_r2_median_min_3_stations"] = float(
            spatial_rows["value"].iloc[0]
        )
        expected["temporal_r2_station_median"] = float(temporal_rows["value"].iloc[0])
        actual = {**overall, **extended}
    else:
        if run_log is None:
            raise ValueError(f"Missing run log for {variant}, seed {seed}")
        saved = run_log["validation_metrics"]
        expected = {
            "mae": float(saved["mae"]),
            "rmse": float(saved["rmse"]),
            "r2": float(saved["r2"]),
            "nmae": float(saved["nmae"]),
            "spatial_r2_median_min_3_stations": float(
                saved["spatial_r2_median_min_3_stations"]
            ),
            "temporal_r2_station_median": float(
                saved["temporal_r2_station_median"]
            ),
        }
        actual = {**overall, **extended}
        if int(saved["valid_cells"]) != EXPECTED_CELLS:
            raise ValueError(f"Unexpected validation cell count in {variant} seed {seed}")

    for metric, expected_value in expected.items():
        actual_value = float(actual[metric])
        if not np.isclose(
            actual_value, expected_value, rtol=0.0, atol=SAVED_METRIC_ATOL
        ):
            raise ValueError(
                f"Saved {variant} seed {seed} {metric}={expected_value} "
                f"does not match recomputed value {actual_value}"
            )


def load_and_score() -> tuple[
    dict[str, dict[int, dict[str, Any]]],
    dict[str, pd.DataFrame],
    pd.DataFrame,
    dict[str, float | int],
]:
    extra_path = PHASE2_ROOT / "extra_metrics.csv"
    if not extra_path.is_file():
        raise FileNotFoundError(f"Missing Phase 2 validation metrics: {extra_path}")
    phase2_extra = pd.read_csv(extra_path, low_memory=False)
    if not set(phase2_extra["split"].dropna().unique()).issubset({"validation"}):
        raise ValueError("Phase 2 extra metrics contain a non-validation split")

    scores: dict[str, dict[int, dict[str, Any]]] = {
        variant: {} for variant in VARIANTS
    }
    seed42_frames: dict[str, pd.DataFrame] = {}
    canonical_index: pd.MultiIndex | None = None
    canonical_target: np.ndarray | None = None
    canonical_valid: np.ndarray | None = None
    baseline_values: dict[str, np.ndarray] | None = None
    baseline_masks: dict[str, np.ndarray] | None = None

    for variant in VARIANTS:
        for seed in SEEDS:
            frame = load_prediction_frame(variant, seed)
            if canonical_index is None:
                canonical_index = frame.index
                canonical_target = frame["target_ug_m3"].to_numpy(dtype=np.float64)
                canonical_valid = frame["target_valid"].to_numpy(dtype=bool)
                if int(canonical_valid.sum()) != EXPECTED_CELLS:
                    raise ValueError(
                        f"Expected {EXPECTED_CELLS} validation cells, "
                        f"found {int(canonical_valid.sum())}"
                    )
            elif not frame.index.equals(canonical_index):
                raise ValueError(f"Validation keys differ for {variant} seed {seed}")

            target_in_run = frame["target_ug_m3"].to_numpy(dtype=np.float64)
            valid_in_run = frame["target_valid"].to_numpy(dtype=bool)
            if not np.array_equal(valid_in_run, canonical_valid):
                raise ValueError(f"Validation mask differs for {variant} seed {seed}")
            valid_target_cells = canonical_valid & np.isfinite(canonical_target)
            if not np.allclose(
                target_in_run[valid_target_cells],
                canonical_target[valid_target_cells],
                rtol=0.0,
                atol=1e-4,
            ):
                raise ValueError(f"Validation target values differ for {variant} seed {seed}")

            prediction = frame["prediction_ug_m3"].to_numpy(dtype=np.float64)
            overall = scores_for_prediction(canonical_target, prediction, canonical_valid)
            if int(overall["n"]) != EXPECTED_CELLS:
                raise ValueError(f"Unexpected model metric count for {variant} seed {seed}")
            extended = compute_extended_metrics(
                frame, canonical_target, prediction, canonical_valid
            )
            run_log = load_run_log(variant, seed) if variant in ("D", "F") else None
            verify_saved_metrics(
                phase2_extra, variant, seed, overall, extended, run_log
            )

            horizon_scores: dict[str, list[dict[str, float | int]]] = {
                metric: [] for metric in ("mae", "r2")
            }
            horizon_steps = frame.index.get_level_values("horizon_step").to_numpy(
                dtype=np.int64
            )
            for step in range(1, 25):
                selected = horizon_steps == step
                result = metric_values(
                    canonical_target[selected],
                    prediction[selected],
                    canonical_valid[selected],
                )
                for metric in horizon_scores:
                    horizon_scores[metric].append(result)
            scores[variant][seed] = {
                "overall": overall,
                "extended": extended,
                "horizon": horizon_scores,
            }

            if variant in ("D", "F"):
                current_baselines = {
                    "same_hour_yesterday": frame[
                        "same_hour_yesterday_ug_m3"
                    ].to_numpy(dtype=np.float64),
                    "last_observed_persistence": frame[
                        "last_observed_persistence_ug_m3"
                    ].to_numpy(dtype=np.float64),
                }
                current_masks = {
                    "same_hour_yesterday": frame["yesterday_observed"].to_numpy(
                        dtype=bool
                    ),
                    "last_observed_persistence": frame[
                        "persistence_available"
                    ].to_numpy(dtype=bool),
                }
                if baseline_values is None:
                    baseline_values = current_baselines
                    baseline_masks = current_masks
                else:
                    for method in current_baselines:
                        if not np.array_equal(
                            current_masks[method], baseline_masks[method]
                        ) or not np.array_equal(
                            current_baselines[method],
                            baseline_values[method],
                            equal_nan=True,
                        ):
                            raise ValueError(
                                f"{method} values differ across D/F validation runs"
                            )

                saved_baselines = run_log["validation_metrics"]["baselines"]
                for method, expected_count in (
                    ("same_hour_yesterday", EXPECTED_YESTERDAY_CELLS),
                    ("last_observed_persistence", EXPECTED_PERSISTENCE_CELLS),
                ):
                    paired = (
                        canonical_valid
                        & current_masks[method]
                        & np.isfinite(canonical_target)
                        & np.isfinite(current_baselines[method])
                    )
                    baseline_metric = metric_values(
                        canonical_target, current_baselines[method], paired
                    )
                    if int(baseline_metric["n"]) != expected_count:
                        raise ValueError(
                            f"{method} expected {expected_count} cells, "
                            f"found {baseline_metric['n']}"
                        )
                    saved = saved_baselines[method]
                    for key in ("mae", "rmse", "r2", "nmae"):
                        if not np.isclose(
                            float(baseline_metric[key]),
                            float(saved[key]),
                            rtol=0.0,
                            atol=SAVED_METRIC_ATOL,
                        ):
                            raise ValueError(
                                f"Saved {method} {key} disagrees with validation CSV"
                            )

            if seed == 42:
                columns = ["prediction_ug_m3", "target_valid"]
                if variant in ("D", "F"):
                    columns.extend(
                        (
                            "same_hour_yesterday_ug_m3",
                            "yesterday_observed",
                            "last_observed_persistence_ug_m3",
                            "persistence_available",
                        )
                    )
                seed42_frames[variant] = frame[columns].copy()

    if canonical_index is None or canonical_target is None or baseline_values is None:
        raise RuntimeError("Validation prediction inputs were incomplete")

    # Store canonical targets and mask separately; each model prediction is scored against them.
    canonical_frame = pd.DataFrame(
        {
            "target_ug_m3": canonical_target,
            "target_valid": canonical_valid,
        },
        index=canonical_index,
    )
    return scores, seed42_frames, canonical_frame, {
        method: metric_values(
            canonical_target,
            baseline_values[method],
            canonical_valid
            & baseline_masks[method]
            & np.isfinite(canonical_target)
            & np.isfinite(baseline_values[method]),
        )
        for method in baseline_values
    }


def mean_sd(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size != len(SEEDS) or not np.isfinite(array).all():
        raise ValueError("Expected three finite seed values")
    return float(array.mean()), float(array.std(ddof=1))


def plot_overall(
    scores: dict[str, dict[int, dict[str, Any]]],
    baselines: dict[str, dict[str, float | int]],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.4))
    baseline_order = ("same_hour_yesterday", "last_observed_persistence")
    labels = list(VARIANTS) + ["Yesterday", "Persistence"]
    for axis, (metric, ylabel) in zip(axes, MODEL_METHODS.values()):
        means: list[float] = []
        deviations: list[float] = []
        colors: list[str] = []
        for variant in VARIANTS:
            values = [
                float(scores[variant][seed]["overall"][metric]) for seed in SEEDS
            ]
            mean, deviation = mean_sd(values)
            means.append(mean)
            deviations.append(deviation)
            colors.append(MODEL_COLORS[variant])
        for method in baseline_order:
            means.append(float(baselines[method][metric]))
            deviations.append(0.0)
            colors.append(BASELINE_COLORS[method])
        positions = np.array((0, 1, 2, 3, 4, 6.2, 8.4))
        bars = axis.bar(
            positions,
            means,
            yerr=deviations,
            capsize=3,
            color=colors,
            alpha=0.92,
        )
        axis.set_xticks(positions, labels, rotation=0)
        axis.set_xlim(-0.7, 9.1)
        axis.set_ylabel(ylabel)
        axis.set_title(ylabel)
        axis.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, means):
            axis.annotate(
                f"{value:.3f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        if metric == "r2":
            axis.axhline(0, color="black", linewidth=0.8)
    fig.suptitle(
        "Validation metrics — model bars are mean ± sample SD across seeds 42–44\n"
        "Models: n=161,835; same-hour yesterday: n=158,683; "
        "last-observed persistence: n=159,173"
    )
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "validation_overall_metrics_a_b_c_d_f.png",
        dpi=200,
        facecolor="white",
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_horizons(
    scores: dict[str, dict[int, dict[str, Any]]],
    seed42_frames: dict[str, pd.DataFrame],
    canonical: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharex=True)
    baseline_source = seed42_frames["D"]
    target = canonical["target_ug_m3"].to_numpy(dtype=np.float64)
    target_valid = canonical["target_valid"].to_numpy(dtype=bool)
    steps = canonical.index.get_level_values("horizon_step").to_numpy(dtype=np.int64)
    for axis, metric, ylabel in (
        (axes[0], "mae", "MAE (µg/m³)"),
        (axes[1], "r2", "R²"),
    ):
        for variant in VARIANTS:
            by_seed = np.asarray(
                [
                    [
                        float(
                            scores[variant][seed]["horizon"][metric][step - 1][
                                metric
                            ]
                        )
                        for step in range(1, 25)
                    ]
                    for seed in SEEDS
                ],
                dtype=np.float64,
            )
            axis.errorbar(
                np.arange(1, 25),
                by_seed.mean(axis=0),
                yerr=by_seed.std(axis=0, ddof=1),
                color=MODEL_COLORS[variant],
                marker="o",
                markersize=3,
                linewidth=1.4,
                capsize=2,
                label=variant,
            )
        for method, column, mask_column, label in (
            (
                "same_hour_yesterday",
                "same_hour_yesterday_ug_m3",
                "yesterday_observed",
                "Same-hour yesterday (n=158,683)",
            ),
            (
                "last_observed_persistence",
                "last_observed_persistence_ug_m3",
                "persistence_available",
                "Last-observed persistence (n=159,173)",
            ),
        ):
            prediction = baseline_source[column].to_numpy(dtype=np.float64)
            available = baseline_source[mask_column].to_numpy(dtype=bool)
            values: list[float] = []
            for step in range(1, 25):
                selected = steps == step
                result = metric_values(
                    target[selected],
                    prediction[selected],
                    target_valid[selected] & available[selected],
                )
                values.append(float(result[metric]))
            axis.plot(
                np.arange(1, 25),
                values,
                color=BASELINE_COLORS[method],
                linestyle="--",
                linewidth=1.5,
                label=label,
            )
        axis.set_xlabel("Forecast horizon step")
        axis.set_ylabel(ylabel)
        axis.set_title(f"Validation {ylabel} by horizon")
        axis.set_xticks(range(1, 25, 2))
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        if metric == "r2":
            axis.axhline(0, color="black", linewidth=0.8)
    fig.suptitle(
        "Horizon metrics — model lines are mean ± sample SD across seeds 42–44; "
        "baseline counts are totals across 24 horizons"
    )
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "validation_horizon_metrics_a_b_c_d_f.png",
        dpi=200,
        facecolor="white",
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_horizon1(
    seed42_frames: dict[str, pd.DataFrame], canonical: pd.DataFrame
) -> None:
    canonical = canonical.reset_index()
    selected = canonical["horizon_step"].to_numpy(dtype=np.int64) == 1
    frame = canonical.loc[selected].copy()
    frame = frame.sort_values(["station_id", "timestamp_utc"])
    baseline_source = seed42_frames["D"].reset_index()
    baseline_source = baseline_source.loc[
        baseline_source["horizon_step"] == 1
    ].copy()
    stations = sorted(frame["station_id"].astype(str).unique())
    fig, axes = plt.subplots(len(stations), 1, figsize=(15, 13), sharex=True)
    for axis, station in zip(axes, stations):
        rows = frame.loc[frame["station_id"].astype(str) == station]
        valid = rows["target_valid"].to_numpy(dtype=bool)
        axis.plot(
            rows["timestamp_utc"],
            rows["target_ug_m3"].where(valid),
            color="black",
            linewidth=0.9,
            label="Actual",
        )
        for variant in VARIANTS:
            predictions = seed42_frames[variant].reset_index()
            predictions = predictions.loc[
                (predictions["horizon_step"] == 1)
                & (predictions["station_id"].astype(str) == station)
            ]
            axis.plot(
                predictions["timestamp_utc"],
                predictions["prediction_ug_m3"].where(
                    predictions["target_valid"].astype(bool)
                ),
                color=MODEL_COLORS[variant],
                linewidth=0.8,
                alpha=0.8,
                label=f"Model {variant}",
            )
        baseline = baseline_source.loc[
            baseline_source["station_id"].astype(str) == station
        ]
        axis.plot(
            baseline["timestamp_utc"],
            baseline["same_hour_yesterday_ug_m3"].where(
                baseline["yesterday_observed"].astype(bool)
            ),
            color=BASELINE_COLORS["same_hour_yesterday"],
            linestyle="--",
            linewidth=0.8,
            label="Same-hour yesterday (total n=158,683)",
        )
        axis.plot(
            baseline["timestamp_utc"],
            baseline["last_observed_persistence_ug_m3"].where(
                baseline["persistence_available"].astype(bool)
            ),
            color=BASELINE_COLORS["last_observed_persistence"],
            linestyle=":",
            linewidth=0.9,
            label="Last-observed persistence (total n=159,173)",
        )
        axis.set_ylabel(f"{station}\nµg/m³")
        axis.grid(alpha=0.2)
    axes[0].legend(loc="upper right", ncol=4, fontsize=7)
    axes[-1].set_xlabel("Target timestamp (UTC)")
    fig.suptitle(
        "Validation horizon-1 time series, seed 42 — baseline traces are shown "
        "only where their own paired-observation masks are available"
    )
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "validation_horizon1_timeseries_a_b_c_d_f.png",
        dpi=200,
        facecolor="white",
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_loss_curves() -> None:
    fig, axes = plt.subplots(1, 5, figsize=(19, 4.8))
    for axis, variant in zip(axes, VARIANTS):
        if variant in ("A", "B", "C"):
            run_dir = PHASE2_ROOT / variant / "seed_42"
            curve_path = run_dir / "loss_curves.csv"
            config_path = run_dir / "config.json"
            if not curve_path.is_file() or not config_path.is_file():
                raise FileNotFoundError(f"Missing loss history or config: {run_dir}")
            curve = pd.read_csv(curve_path)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            best_epoch = int(config["best_epoch"])
            axis.plot(curve["epoch"], curve["train_loss"], label="Train")
            axis.plot(curve["epoch"], curve["val_loss"], label="Validation")
            axis.axvline(
                best_epoch,
                color="black",
                linestyle=":",
                label=f"Best epoch {best_epoch}",
            )
            axis.legend(fontsize=8)
        else:
            log = load_run_log(variant, 42)
            best_epoch = int(log["best_epoch"])
            axis.set_xlim(0, 60)
            axis.axvline(
                best_epoch,
                color="black",
                linestyle=":",
                label=f"Best epoch {best_epoch}",
            )
            axis.text(
                0.5,
                0.55,
                "Per-epoch loss history\nnot saved",
                transform=axis.transAxes,
                ha="center",
                va="center",
                fontsize=9,
            )
            axis.legend(fontsize=8)
        axis.set_title(f"Variant {variant}")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Masked loss (standardized target space)")
        axis.grid(alpha=0.25)
    fig.suptitle(
        "Main-run loss histories, seed 42 — D/F best epochs are marked, "
        "but their per-epoch loss curves were not saved"
    )
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "validation_loss_curves_seed42_a_b_c_d_f.png",
        dpi=200,
        facecolor="white",
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_extended_metrics(
    scores: dict[str, dict[int, dict[str, Any]]]
) -> None:
    specs = (
        ("spatial_r2_median_min_3_stations", "Spatial R² median (min. 3 stations)"),
        ("temporal_r2_station_median", "Temporal R² station median"),
        ("nmae", "nMAE"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for axis, (metric, label) in zip(axes, specs):
        means: list[float] = []
        deviations: list[float] = []
        for variant in VARIANTS:
            mean, deviation = mean_sd(
                [
                    float(scores[variant][seed]["extended"][metric])
                    for seed in SEEDS
                ]
            )
            means.append(mean)
            deviations.append(deviation)
        positions = np.arange(len(VARIANTS))
        bars = axis.bar(
            positions,
            means,
            yerr=deviations,
            capsize=4,
            color=[MODEL_COLORS[variant] for variant in VARIANTS],
            alpha=0.92,
        )
        axis.set_xticks(positions, VARIANTS)
        axis.set_ylabel(label)
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, means):
            axis.annotate(
                f"{value:.3f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        if "r2" in metric:
            axis.axhline(0, color="black", linewidth=0.8)
    fig.suptitle(
        "Validation spatial/temporal metrics and nMAE — mean ± sample SD "
        "across seeds 42–44; every model uses 161,835 valid cells"
    )
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "validation_spatial_temporal_nmae_a_b_c_d_f.png",
        dpi=200,
        facecolor="white",
        bbox_inches="tight",
    )
    plt.close(fig)


def write_readme() -> None:
    contents = """# Phase 3 validation figures

All model and baseline scores use validation predictions only. The loss
figure also shows saved training and validation optimization curves. No locked
split or checkpoint inference was performed by the figure generator. Seeds
are 42, 43, and 44; model error bars show the mean and sample standard
deviation (`ddof=1`) across those three seeds unless noted.

The compared variants are A, B, C, D, and F. Dataset E has no supplied run
outputs in the requested source folders and is not included. The script checks
that each variant/seed has the same validation prediction keys, target mask,
and 161,835 valid target cells. Targets are aligned to the A seed-42
validation rows; stored targets must agree within 1e-4 µg/m³.

Input differences matter when interpreting comparisons: A/B/C use
forward-filled inputs; D/F use zero-fill plus a mask; F also includes extra
time features. All five variants are scored on the same 161,835 validation
cells.

Same-hour-yesterday is evaluated only on its `yesterday_observed` paired
subset (158,683 cells). Last-observed persistence is evaluated only on its
`persistence_available` paired subset (159,173 cells). The figure generator
validates those counts and the saved baseline metrics. Overall baseline scores
and horizon curves use each baseline's own paired subset; horizon-level counts
vary by forecast step. Time-series traces are masked independently for each
baseline. Model scores use all 161,835 valid cells.

| File | Contents | Source data |
|---|---|---|
| `validation_overall_metrics_a_b_c_d_f.png` | MAE, RMSE, and R²; model mean ± sample SD plus both baselines, with cell counts in the figure caption | A/B/C/D/F `validation_predictions.csv`, seeds 42–44; baseline columns from D/F validation CSVs |
| `validation_horizon_metrics_a_b_c_d_f.png` | MAE and R² by forecast horizon; model seed mean ± sample SD plus both subset-specific baseline curves | A/B/C/D/F `validation_predictions.csv`, seeds 42–44 |
| `validation_horizon1_timeseries_a_b_c_d_f.png` | Horizon-1 validation actuals, all five seed-42 models, and the two individually masked baseline traces at each station | A/B/C/D/F `validation_predictions.csv`, seed 42 |
| `validation_loss_curves_seed42_a_b_c_d_f.png` | Train/validation loss and best epoch for A/B/C; D/F best-epoch markers with explicit missing-history annotations | A/B/C `loss_curves.csv` and `config.json`; D/F `run_log.json` |
| `validation_spatial_temporal_nmae_a_b_c_d_f.png` | Spatial R² median (minimum three stations), temporal station-median R², and nMAE; mean ± sample SD | A/B/C `validation_predictions.csv` (checked against `extra_metrics.csv`); D/F validation CSVs (checked against `run_log.json`) |

## Skipped figure

The train-versus-validation generalization-gap plot was not generated. D/F
`run_log.json` contains training window counts but no train metrics, and their
run folders contain no saved train-metric table. No train-split inference was
performed to create one.

## Missing loss histories

D/F seed-42 run folders do not contain `loss_curves.csv`; their run logs do
contain `best_epoch`. The loss figure marks those epochs and labels the missing
per-epoch curves rather than inventing or reconstructing values.

The metrics were recomputed from saved prediction CSVs using the repository's
`metrics_extra` definitions and checked against the saved Phase 2 extra-metric
rows or Phase 3 run logs. The original Phase 2 figure generator and
`results/phase2` contents were not modified.
"""
    (FIGURE_DIR / "README.md").write_text(contents, encoding="utf-8")


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    scores, seed42_frames, canonical, baselines = load_and_score()
    plot_overall(scores, baselines)
    plot_horizons(scores, seed42_frames, canonical)
    plot_horizon1(seed42_frames, canonical)
    plot_loss_curves()
    plot_extended_metrics(scores)
    write_readme()
    print(f"figures={FIGURE_DIR}")
    print(
        f"validation_cells={EXPECTED_CELLS} "
        f"same_hour_yesterday_cells={EXPECTED_YESTERDAY_CELLS} "
        f"last_observed_cells={EXPECTED_PERSISTENCE_CELLS}"
    )
    print("generalization_gap=skipped; train metrics are not saved for D/F")


if __name__ == "__main__":
    main()
