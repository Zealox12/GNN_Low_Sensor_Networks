import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Patch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import RESULTS_DIR, VARIANT_DATA_DIRS
from src.engine.handoff_dataset import HandoffDataset
from src.engine.target_transforms import inverse_transform
from src.models.wind_gated_stgnn import WindGatedSTGNN


PHASE_DIR = PROJECT_ROOT / "results" / "phase2"
FIGURE_DIR = RESULTS_DIR / "phase2" / "figures"
RAW_PATH = PROJECT_ROOT / "data" / "processed" / "stages" / "stage1_raw_pre_test.csv"
METRIC_PATH = PHASE_DIR / "metrics_mae_rmse_r2.csv"
WEATHER_MODE = "oracle future weather (ERA5 actuals)"
TITLE_SUFFIX = f"{WEATHER_MODE}, seed 42"
VARIANT_FOLDERS = {
    "A": "data_A_baseline",
    "B": "data_B_log_transform",
    "C": "data_C_clipped_log_transform",
}
FIGURE_STEMS = (
    "fig01_overall_mae",
    "fig02_overall_rmse",
    "fig03_overall_r2",
    "fig04_yesterday_observed_subset",
    "fig05_per_station_mae",
    "fig06_per_station_r2",
    "fig07_per_horizon_mae",
    "fig08_per_horizon_rmse",
    "fig09_per_horizon_r2",
    "fig10_horizon_group_summary",
    "fig11_timeseries_validation",
    "fig13_zoom_validation",
    "fig15_rolling_mae",
    "fig16_scatter_pred_vs_actual",
    "fig17_error_distribution",
    "fig18_loss_curves_all",
    "fig19_generalization_gap",
    "fig20_pm25_distribution",
    "fig21_summary_dashboard",
)
COLORS = {
    "A": "#4C78A8",
    "B": "#F58518",
    "C": "#54A24B",
    "same_hour_yesterday": "#7F7F7F",
    "persistence": "#B279A2",
}
DISPLAY_NAMES = {
    "A": "Model A",
    "B": "Model B",
    "C": "Model C",
    "same_hour_yesterday": "Same-hour-yesterday",
    "persistence": "Last-observed persistence",
}
METRICS = ("mae", "rmse", "r2")
SPLITS = ("validation",)
METRIC_LABELS = {
    "mae": "MAE (µg/m3)",
    "rmse": "RMSE (µg/m3)",
    "r2": "R^2 (unitless)",
}
METRIC_SCOPE_METHOD = {
    "A": "A",
    "B": "B",
    "C": "C",
    "same_hour_yesterday": "same_hour_yesterday_observed_only",
    "persistence": "last_observed_persistence",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
    }
)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def save_figure(
    fig: plt.Figure, stem: str, rows: list[dict[str, Any]], top: float = 0.92
) -> None:
    fig.tight_layout(rect=(0, 0.035, 1, top))
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=200, facecolor="white")
    pd.DataFrame(rows).to_csv(FIGURE_DIR / f"{stem}.csv", index=False)
    plt.close(fig)


def decorate(fig: plt.Figure, title: str, footnote: str | None = None) -> None:
    fig.suptitle(f"{title} — {TITLE_SUFFIX}", fontsize=13, fontweight="bold", y=0.985)
    if footnote:
        fig.text(0.01, 0.008, footnote, ha="left", va="bottom", fontsize=10)


def load_inputs() -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame], pd.DataFrame]:
    metrics = read_csv(METRIC_PATH)
    required = {
        "split",
        "variant_or_baseline",
        "scope",
        "scope_value",
        "n",
        "mae",
        "rmse",
        "r2",
    }
    if not required.issubset(metrics.columns):
        raise ValueError(f"Metric CSV is missing fields: {sorted(required - set(metrics.columns))}")
    predictions: dict[tuple[str, str], pd.DataFrame] = {}
    for variant, folder in VARIANT_FOLDERS.items():
        for split in SPLITS:
            frame = read_csv(PHASE_DIR / folder / f"{split}_predictions.csv")
            expected = {
                "variant",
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
            }
            if not expected.issubset(frame.columns):
                raise ValueError(
                    f"{variant}/{split} predictions are missing {sorted(expected - set(frame.columns))}"
                )
            if set(frame["variant"].astype(str)) != {variant}:
                raise ValueError(f"Unexpected variant label in {variant}/{split} predictions")
            if set(frame["split"].astype(str)) != {split}:
                raise ValueError(f"Unexpected split label in {variant}/{split} predictions")
            if set(frame["weather_mode"].astype(str)) != {WEATHER_MODE}:
                raise ValueError(f"Unexpected weather mode in {variant}/{split} predictions")
            frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
            frame["station_id"] = frame["station_id"].astype(int)
            frame["horizon_step"] = frame["horizon_step"].astype(int)
            frame["target_valid"] = frame["target_valid"].astype(bool)
            frame["yesterday_observed"] = frame["yesterday_observed"].astype(bool)
            predictions[(variant, split)] = frame

    for split in SPLITS:
        reference = predictions[("A", split)]
        keys = ["timestamp_utc", "station_id", "horizon_step"]
        for variant in ("B", "C"):
            frame = predictions[(variant, split)]
            if not reference[keys].equals(frame[keys]):
                raise ValueError(f"{variant}/{split} prediction keys do not match A")
            if not reference["target_valid"].equals(frame["target_valid"]):
                raise ValueError(f"{variant}/{split} target mask does not match A")
            if not np.allclose(
                reference["target_ug_m3"].to_numpy(float),
                frame["target_ug_m3"].to_numpy(float),
                equal_nan=True,
                rtol=0,
                atol=1e-4,
            ):
                raise ValueError(f"{variant}/{split} targets do not match A")

    raw = pd.read_csv(RAW_PATH, parse_dates=["timestamp"])
    if raw.duplicated(["timestamp", "station_id"]).any():
        raise ValueError("Raw station observations contain duplicate timestamp/station keys")
    return metrics, predictions, raw


def metric_value(
    metrics: pd.DataFrame,
    split: str,
    method: str,
    scope: str,
    scope_value: str,
    metric: str,
) -> float:
    method_key = METRIC_SCOPE_METHOD[method]
    selected = metrics.loc[
        (metrics["split"] == split)
        & (metrics["variant_or_baseline"] == method_key)
        & (metrics["scope"] == scope)
        & (metrics["scope_value"].astype(str) == scope_value)
    ]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one metric row for {split}/{method_key}/{scope}/{scope_value}, "
            f"found {len(selected)}"
        )
    return float(selected.iloc[0][metric])


def metric_n(
    metrics: pd.DataFrame, split: str, method: str, scope: str, scope_value: str
) -> int:
    method_key = METRIC_SCOPE_METHOD[method]
    selected = metrics.loc[
        (metrics["split"] == split)
        & (metrics["variant_or_baseline"] == method_key)
        & (metrics["scope"] == scope)
        & (metrics["scope_value"].astype(str) == scope_value)
    ]
    if len(selected) != 1:
        raise ValueError(f"Expected one metric n row, found {len(selected)}")
    return int(selected.iloc[0]["n"])


def validate_overall_metrics(metrics: pd.DataFrame, predictions: dict[tuple[str, str], pd.DataFrame]) -> None:
    for variant in ("A", "B", "C"):
        for split in SPLITS:
            frame = predictions[(variant, split)]
            valid = frame["target_valid"].to_numpy() & np.isfinite(
                frame["target_ug_m3"].to_numpy(float)
            )
            target = frame.loc[valid, "target_ug_m3"].to_numpy(float)
            prediction = frame.loc[valid, "prediction_ug_m3"].to_numpy(float)
            error = prediction - target
            calculated = {
                "mae": float(np.abs(error).mean()),
                "rmse": float(np.sqrt(np.square(error).mean())),
                "r2": float(
                    1
                    - np.square(error).sum()
                    / np.square(target - target.mean()).sum()
                ),
            }
            for name, value in calculated.items():
                reference = metric_value(metrics, split, variant, "overall", "all_valid", name)
                if not math.isclose(value, reference, abs_tol=1e-6, rel_tol=0):
                    raise ValueError(
                        f"{variant}/{split} {name} differs from metrics CSV by "
                        f"{abs(value - reference):.9g}, greater than 1e-6"
                    )
    print("Verified overall prediction MAE/RMSE/R^2 against metrics CSV within 1e-6.")


def method_scope(method: str, subset: str = "all_valid") -> str:
    if method == "same_hour_yesterday":
        return "yesterday_observed"
    return subset


def bar_figure(
    metrics: pd.DataFrame,
    stem: str,
    metric: str,
    methods: tuple[str, ...],
    subset: str,
    title: str,
    footnote: str | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(methods))
    width = 0.34
    rows: list[dict[str, Any]] = []
    for split_index, split in enumerate(SPLITS):
        offset = (split_index - 0.5) * width
        values = []
        for method in methods:
            scope_value = method_scope(method, subset)
            value = metric_value(metrics, split, method, "overall", scope_value, metric)
            n = metric_n(metrics, split, method, "overall", scope_value)
            values.append(value)
            rows.append(
                {
                    "split": split,
                    "method": method,
                    "scope": scope_value,
                    "n": n,
                    "metric": metric,
                    "value": value,
                }
            )
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=split.title(),
            color=[COLORS[method] for method in methods],
            edgecolor="black",
            linewidth=0.35,
            alpha=1.0 if split == "validation" else 0.58,
        )
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.3f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
                rotation=90 if len(methods) > 4 else 0,
            )
    ax.set_xticks(x, [DISPLAY_NAMES[method] for method in methods], rotation=10, ha="right")
    ax.set_ylabel(METRIC_LABELS[metric])
    ax.set_title(title)
    ax.legend(handles=[
        Patch(facecolor="#777777", alpha=1.0, label="Validation"),
        Patch(facecolor="#777777", alpha=0.58, label="Test"),
    ])
    if metric == "r2":
        ax.axhline(0, color="black", linewidth=0.8)
    decorate(fig, title, footnote)
    save_figure(fig, stem, rows)


def plot_overall_and_subset(metrics: pd.DataFrame) -> None:
    overall_methods = ("A", "B", "C", "same_hour_yesterday", "persistence")
    note = "Same-hour-yesterday is evaluated only where the previous-day raw observation exists."
    for stem, metric, title in (
        ("fig01_overall_mae", "mae", "Overall MAE"),
        ("fig02_overall_rmse", "rmse", "Overall RMSE"),
        ("fig03_overall_r2", "r2", "Overall R^2"),
    ):
        bar_figure(metrics, stem, metric, overall_methods, "all_valid", title, note)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.7))
    methods = ("A", "B", "C", "same_hour_yesterday")
    rows: list[dict[str, Any]] = []
    x = np.arange(len(methods))
    width = 0.34
    for ax, metric in zip(axes, METRICS):
        for split_index, split in enumerate(SPLITS):
            offset = (split_index - 0.5) * width
            values = [
                metric_value(metrics, split, method, "overall", "yesterday_observed", metric)
                for method in methods
            ]
            bars = ax.bar(
                x + offset,
                values,
                width,
                label=split.title(),
                color=[COLORS[method] for method in methods],
                alpha=1.0 if split == "validation" else 0.58,
                edgecolor="black",
                linewidth=0.35,
            )
            for method, bar, value in zip(methods, bars, values):
                rows.append(
                    {
                        "split": split,
                        "method": method,
                        "scope": "yesterday_observed",
                        "n": metric_n(metrics, split, method, "overall", "yesterday_observed"),
                        "metric": metric,
                        "value": value,
                    }
                )
                ax.annotate(
                    f"{value:.3f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    rotation=90,
                )
        ax.set_xticks(x, [DISPLAY_NAMES[method] for method in methods], rotation=15, ha="right")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(metric.upper() if metric != "r2" else "R^2")
        if metric == "r2":
            ax.axhline(0, color="black", linewidth=0.8)
    axes[0].legend()
    title = "Model and baseline comparison on identical yesterday-observed targets"
    decorate(fig, title, "Every method uses the same valid targets with a real observation 24 hours earlier.")
    save_figure(fig, "fig04_yesterday_observed_subset", rows)


def plot_station_metrics(metrics: pd.DataFrame, metric: str, stem: str) -> None:
    stations = sorted(
        int(value.split("|")[0])
        for value in metrics.loc[metrics["scope"] == "station", "scope_value"].unique()
    )
    stations = sorted(set(stations))
    methods = ("A", "B", "C", "same_hour_yesterday")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    x = np.arange(len(stations))
    width = 0.18
    rows: list[dict[str, Any]] = []
    for ax, split in zip(axes, SPLITS):
        for index, method in enumerate(methods):
            values = []
            for station in stations:
                scope_value = f"{station}|yesterday_observed"
                value = metric_value(metrics, split, method, "station", scope_value, metric)
                values.append(value)
                rows.append(
                    {
                        "split": split,
                        "station_id": station,
                        "method": method,
                        "scope": "yesterday_observed",
                        "n": metric_n(metrics, split, method, "station", scope_value),
                        "metric": metric,
                        "value": value,
                    }
                )
            ax.bar(
                x + (index - (len(methods) - 1) / 2) * width,
                values,
                width,
                color=COLORS[method],
                label=DISPLAY_NAMES[method],
                edgecolor="black",
                linewidth=0.3,
            )
        ax.set_xticks(x, [str(station) for station in stations], rotation=20, ha="right")
        ax.set_xlabel("Station ID")
        ax.set_title(split.title())
    axes[0].set_ylabel(METRIC_LABELS[metric])
    if metric == "r2":
        for ax in axes:
            ax.axhline(0, color="black", linewidth=0.8)
    axes[1].legend(loc="best", ncol=2)
    title = f"Per-station {metric.upper() if metric != 'r2' else 'R^2'} (yesterday-observed subset)"
    decorate(fig, title, "All four methods use identical masked-valid targets with an observed same-hour-yesterday value.")
    save_figure(fig, stem, rows)


def plot_horizon_metrics(metrics: pd.DataFrame, metric: str, stem: str) -> None:
    methods = ("A", "B", "C", "same_hour_yesterday", "persistence")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), sharey=True)
    rows: list[dict[str, Any]] = []
    best_variant = min(
        ("A", "B", "C"),
        key=lambda method: metric_value(metrics, "validation", method, "overall", "all_valid", "mae"),
    )
    crossing: dict[str, int | None] = {}
    for ax, split in zip(axes, SPLITS):
        horizon_values: dict[str, list[float]] = {}
        for method in methods:
            subset = method_scope(method, "yesterday_observed")
            values = []
            for step in range(1, 25):
                scope_value = f"{step}|{subset}"
                value = metric_value(metrics, split, method, "horizon", scope_value, metric)
                values.append(value)
                rows.append(
                    {
                        "split": split,
                        "horizon_step": step,
                        "method": method,
                        "scope": subset,
                        "n": metric_n(metrics, split, method, "horizon", scope_value),
                        "metric": metric,
                        "value": value,
                    }
                )
            horizon_values[method] = values
            ax.plot(
                np.arange(1, 25),
                values,
                marker="o",
                markersize=3,
                linewidth=1.7,
                color=COLORS[method],
                label=DISPLAY_NAMES[method],
            )
        variant_values = horizon_values[best_variant]
        yesterday_values = horizon_values["same_hour_yesterday"]
        crossover = next(
            (step for step, (model_value, baseline_value) in enumerate(zip(variant_values, yesterday_values), start=1)
             if model_value > baseline_value),
            None,
        )
        crossing[split] = crossover
        if crossover is not None:
            ax.axvline(crossover, color="#333333", linestyle=":", linewidth=1.3)
        ax.set_xlabel("Forecast horizon step (hour)")
        ax.set_title(split.title())
        ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    axes[0].set_ylabel(METRIC_LABELS[metric])
    if metric == "r2":
        for ax in axes:
            ax.axhline(0, color="black", linewidth=0.8)
    axes[1].legend(loc="best")
    crossover_rows = [
        {
            "split": split,
            "best_validation_variant_by_raw_mae": best_variant,
            "first_step_model_worse_than_yesterday": crossing[split],
            "metric": metric,
        }
        for split in SPLITS
    ]
    rows.extend(crossover_rows)
    title = f"Per-horizon {metric.upper() if metric != 'r2' else 'R^2'} (matched yesterday-observed targets)"
    decorate(
        fig,
        title,
        f"Vertical line marks first step where validation-selected {best_variant} has higher raw MAE than same-hour-yesterday, when such a step exists.",
    )
    save_figure(fig, stem, rows)


def plot_horizon_groups(metrics: pd.DataFrame) -> None:
    groups = ("1-6", "7-12", "13-24")
    methods = ("C", "same_hour_yesterday")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    rows: list[dict[str, Any]] = []
    x = np.arange(len(groups))
    width = 0.19
    for metric_index, metric in enumerate(("mae", "r2")):
        ax = axes[metric_index]
        for split_index, split in enumerate(SPLITS):
            for method_index, method in enumerate(methods):
                offset = (
                    (split_index - 0.5) * width * 2
                    + (method_index - 0.5) * width * 0.8
                )
                values = [
                    metric_value(
                        metrics,
                        split,
                        method,
                        "horizon_group",
                        f"{group}|yesterday_observed",
                        metric,
                    )
                    for group in groups
                ]
                ax.bar(
                    x + offset,
                    values,
                    width * 0.8,
                    color=COLORS[method],
                    alpha=1.0 if split == "validation" else 0.58,
                    edgecolor="black",
                    linewidth=0.3,
                    label=f"{DISPLAY_NAMES[method]} / {split}",
                )
                for group, value in zip(groups, values):
                    scope_value = f"{group}|yesterday_observed"
                    rows.append(
                        {
                            "split": split,
                            "horizon_group": group,
                            "method": method,
                            "scope": "yesterday_observed",
                            "n": metric_n(metrics, split, method, "horizon_group", scope_value),
                            "metric": metric,
                            "value": value,
                        }
                    )
        ax.set_xticks(x, groups)
        ax.set_xlabel("Horizon group (hours)")
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title("MAE" if metric == "mae" else "R^2")
        if metric == "r2":
            ax.axhline(0, color="black", linewidth=0.8)
    handles = [
        Patch(facecolor=COLORS["C"], alpha=1, label="Model C / validation"),
        Patch(facecolor=COLORS["C"], alpha=0.58, label="Model C / test"),
        Patch(facecolor=COLORS["same_hour_yesterday"], alpha=1, label="Yesterday / validation"),
        Patch(facecolor=COLORS["same_hour_yesterday"], alpha=0.58, label="Yesterday / test"),
    ]
    axes[1].legend(handles=handles, loc="best")
    title = "Horizon-group metrics: Model C vs same-hour-yesterday"
    decorate(fig, title, "Matched masked-valid targets where the same-hour-yesterday raw value is observed.")
    save_figure(fig, "fig10_horizon_group_summary", rows)


def split_frame(predictions: dict[tuple[str, str], pd.DataFrame], split: str) -> pd.DataFrame:
    base = predictions[("C", split)]
    data: dict[str, Any] = {
        "timestamp_utc": base["timestamp_utc"],
        "station_id": base["station_id"],
        "horizon_step": base["horizon_step"],
        "target_ug_m3": base["target_ug_m3"],
        "target_valid": base["target_valid"],
        "same_hour_yesterday_ug_m3": base["same_hour_yesterday_ug_m3"],
        "yesterday_observed": base["yesterday_observed"],
    }
    for variant in ("A", "B", "C"):
        data[f"model_{variant}_ug_m3"] = predictions[(variant, split)]["prediction_ug_m3"]
    return pd.DataFrame(data)


def plot_timeseries(predictions: dict[tuple[str, str], pd.DataFrame], split: str) -> None:
    frame = split_frame(predictions, split)
    frame = frame.loc[frame["horizon_step"] == 1].copy()
    frame["actual_plot"] = frame["target_ug_m3"].where(frame["target_valid"])
    frame["yesterday_plot"] = frame["same_hour_yesterday_ug_m3"].where(
        frame["yesterday_observed"] & frame["target_valid"]
    )
    stations = sorted(frame["station_id"].unique())
    fig, axes = plt.subplots(5, 1, figsize=(15, 13), sharex=True)
    rows: list[dict[str, Any]] = []
    styles = [
        ("actual", "Actual", "#111111", "-", 1.3),
        ("model_A_ug_m3", "Model A", COLORS["A"], "-", 0.85),
        ("model_B_ug_m3", "Model B", COLORS["B"], "-", 0.85),
        ("model_C_ug_m3", "Model C", COLORS["C"], "-", 1.1),
        ("yesterday_plot", "Same-hour-yesterday", COLORS["same_hour_yesterday"], "--", 0.9),
    ]
    for ax, station in zip(axes, stations):
        part = frame.loc[frame["station_id"] == station].sort_values("timestamp_utc")
        times = part["timestamp_utc"]
        ax.plot(times, part["actual_plot"], color="#111111", linewidth=1.3, label="Actual")
        for column, label, color, linestyle, linewidth in styles[1:]:
            if column == "yesterday_plot":
                values = part[column]
            else:
                values = part[column].where(part["target_valid"])
            ax.plot(
                times,
                values,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
                alpha=0.72 if column in {"model_A_ug_m3", "model_B_ug_m3"} else 1,
                label=label,
            )
        ax.set_ylabel("PM2.5\n(µg/m3)")
        ax.set_title(f"Station {station}", loc="left")
        for _, row in part.iterrows():
            for column, label, *_ in styles:
                value = row["actual_plot"] if column == "actual" else row[column]
                if column not in {"actual", "yesterday_plot"} and not row["target_valid"]:
                    value = np.nan
                if column == "yesterday_plot" and not (
                    row["target_valid"] and row["yesterday_observed"]
                ):
                    value = np.nan
                rows.append(
                    {
                        "split": split,
                        "timestamp_utc": row["timestamp_utc"].isoformat(),
                        "station_id": station,
                        "horizon_step": 1,
                        "series": label,
                        "value_ug_m3": value,
                        "target_valid": bool(row["target_valid"]),
                    }
                )
    axes[-1].set_xlabel("Target time (UTC)")
    axes[-1].xaxis.set_major_locator(mdates.AutoDateLocator())
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(axes[-1].xaxis.get_major_locator()))
    axes[0].legend(loc="upper right", ncol=5)
    title = f"Horizon-1 time series — {split}"
    decorate(fig, title, "Missing targets remain gaps; same-hour-yesterday is shown only for observed raw values.")
    save_figure(fig, f"fig{'11' if split == 'validation' else '12'}_timeseries_{split}", rows)


def choose_zoom_window(frame: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    h1 = frame.loc[
        (frame["horizon_step"] == 1)
        & frame["target_valid"]
        & np.isfinite(frame["target_ug_m3"])
    ]
    if h1.empty:
        raise ValueError("No masked-valid horizon-1 targets available for zoom selection")
    peak_row = h1.loc[h1["target_ug_m3"].idxmax()]
    peak_date = peak_row["timestamp_utc"].normalize()
    start = peak_date - pd.Timedelta(days=3)
    end = start + pd.Timedelta(days=7)
    minimum = frame["timestamp_utc"].min().normalize()
    maximum = frame["timestamp_utc"].max().normalize() + pd.Timedelta(days=1)
    if start < minimum:
        start, end = minimum, minimum + pd.Timedelta(days=7)
    if end > maximum:
        end, start = maximum, maximum - pd.Timedelta(days=7)
    return start, end


def plot_zoom(predictions: dict[tuple[str, str], pd.DataFrame], split: str) -> None:
    frame = split_frame(predictions, split)
    start, end = choose_zoom_window(frame)
    frame = frame.loc[(frame["timestamp_utc"] >= start) & (frame["timestamp_utc"] < end)]
    stations = sorted(frame["station_id"].unique())
    fig, axes = plt.subplots(5, 2, figsize=(16, 13), sharex="col")
    rows: list[dict[str, Any]] = []
    for column_index, step in enumerate((1, 24)):
        for row_index, station in enumerate(stations):
            ax = axes[row_index, column_index]
            part = frame.loc[
                (frame["station_id"] == station)
                & (frame["horizon_step"] == step)
            ].sort_values("timestamp_utc")
            valid = part["target_valid"] & np.isfinite(part["target_ug_m3"])
            baseline_valid = valid & part["yesterday_observed"] & np.isfinite(
                part["same_hour_yesterday_ug_m3"]
            )
            ax.plot(
                part["timestamp_utc"],
                part["target_ug_m3"].where(valid),
                color="#111111",
                linewidth=1.2,
                label="Actual",
            )
            ax.plot(
                part["timestamp_utc"],
                part["model_C_ug_m3"].where(valid),
                color=COLORS["C"],
                linewidth=1,
                label="Model C",
            )
            ax.plot(
                part["timestamp_utc"],
                part["same_hour_yesterday_ug_m3"].where(baseline_valid),
                color=COLORS["same_hour_yesterday"],
                linestyle="--",
                linewidth=0.9,
                label="Same-hour-yesterday",
            )
            ax.set_ylabel(f"{station}\nµg/m3")
            if row_index == 0:
                ax.set_title(f"Horizon {step}")
            for _, item in part.iterrows():
                for series, column, keep in (
                    ("actual", "target_ug_m3", bool(item["target_valid"])),
                    ("model_C", "model_C_ug_m3", bool(item["target_valid"])),
                    (
                        "same_hour_yesterday",
                        "same_hour_yesterday_ug_m3",
                        bool(item["target_valid"] and item["yesterday_observed"]),
                    ),
                ):
                    rows.append(
                        {
                            "split": split,
                            "timestamp_utc": item["timestamp_utc"].isoformat(),
                            "station_id": station,
                            "horizon_step": step,
                            "series": series,
                            "value_ug_m3": item[column] if keep else np.nan,
                            "target_valid": bool(item["target_valid"]),
                            "yesterday_observed": bool(item["yesterday_observed"]),
                        }
                    )
    for ax in axes[-1, :]:
        ax.set_xlabel("Target time (UTC)")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.tick_params(axis="x", rotation=35)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
    )
    title = f"Seven-day peak window — {split} — {start.date()} to {(end - pd.Timedelta(days=1)).date()}"
    decorate(fig, title, "Window contains the split's maximum observed horizon-1 PM2.5 value; missing targets remain gaps.")
    stem = "fig13_zoom_validation" if split == "validation" else "fig14_zoom_test"
    save_figure(fig, stem, rows, top=0.89)


def plot_rolling_mae(predictions: dict[tuple[str, str], pd.DataFrame]) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))
    rows: list[dict[str, Any]] = []
    split_ranges: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {}
    for split in SPLITS:
        frame = split_frame(predictions, split)
        frame = frame.loc[
            (frame["horizon_step"] == 1)
            & frame["target_valid"]
            & frame["yesterday_observed"]
        ].copy()
        frame["target_time"] = frame["timestamp_utc"].dt.floor("h")
        frame["error_C"] = (
            frame["model_C_ug_m3"].to_numpy(float) - frame["target_ug_m3"].to_numpy(float)
        )
        frame["error_yesterday"] = (
            frame["same_hour_yesterday_ug_m3"].to_numpy(float)
            - frame["target_ug_m3"].to_numpy(float)
        )
        sums = frame.groupby("target_time").agg(
            sum_C=("error_C", lambda values: np.abs(values).sum()),
            n_C=("error_C", "count"),
            sum_yesterday=("error_yesterday", lambda values: np.abs(values).sum()),
            n_yesterday=("error_yesterday", "count"),
        )
        hour_index = pd.date_range(sums.index.min(), sums.index.max(), freq="h", tz="UTC")
        sums = sums.reindex(hour_index)
        sums.index.name = "timestamp_utc"
        for method, color, sum_col, n_col in (
            ("C", COLORS["C"], "sum_C", "n_C"),
            ("same_hour_yesterday", COLORS["same_hour_yesterday"], "sum_yesterday", "n_yesterday"),
        ):
            total = sums[sum_col].rolling(24, min_periods=24).sum()
            count = sums[n_col].rolling(24, min_periods=24).sum()
            rolling = total / count
            linestyle = "-" if split == "validation" else "--"
            ax.plot(
                sums.index,
                rolling,
                color=color,
                linestyle=linestyle,
                linewidth=1.6,
                label=f"{DISPLAY_NAMES[method]} / {split}",
            )
            for timestamp, value, n in zip(sums.index, rolling, count):
                rows.append(
                    {
                        "split": split,
                        "timestamp_utc": timestamp.isoformat(),
                        "method": method,
                        "rolling_window_hours": 24,
                        "n": int(n) if pd.notna(n) else 0,
                        "mae_ug_m3": value,
                    }
                )
        split_ranges[split] = (sums.index.min(), sums.index.max())
    boundary = split_ranges["test"][0]
    ax.axvline(boundary, color="#333333", linestyle=":", linewidth=1.2, label="Validation/test boundary")
    ax.set_ylabel("Rolling MAE (µg/m3)")
    ax.set_xlabel("Target time (UTC)")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.legend(loc="best", ncol=2)
    decorate(
        fig,
        "Rolling 24-hour MAE — Model C vs same-hour-yesterday",
        "Both methods use identical masked-valid horizon-1 targets where yesterday's raw observation exists; dashed curves denote test.",
    )
    save_figure(fig, "fig15_rolling_mae", rows)


def plot_scatter(predictions: dict[tuple[str, str], pd.DataFrame], metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    rows: list[dict[str, Any]] = []
    for row_index, split in enumerate(SPLITS):
        frame = predictions[("C", split)]
        for column_index, step in enumerate((1, 24)):
            ax = axes[row_index, column_index]
            subset = frame.loc[frame["horizon_step"] == step]
            valid = subset["target_valid"].to_numpy() & np.isfinite(
                subset["target_ug_m3"].to_numpy(float)
            )
            actual = subset.loc[valid, "target_ug_m3"].to_numpy(float)
            predicted = subset.loc[valid, "prediction_ug_m3"].to_numpy(float)
            low = float(min(actual.min(), predicted.min()))
            high = float(max(actual.max(), predicted.max()))
            pad = (high - low) * 0.03 or 1.0
            ax.scatter(actual, predicted, s=8, alpha=0.18, color=COLORS["C"], edgecolors="none")
            ax.plot([low - pad, high + pad], [low - pad, high + pad], color="#222222", linestyle="--")
            r2 = metric_value(metrics, split, "C", "horizon", f"{step}|all_valid", "r2")
            n = metric_n(metrics, split, "C", "horizon", f"{step}|all_valid")
            ax.text(0.03, 0.96, f"R^2={r2:.4f}\nn={n}", transform=ax.transAxes, va="top")
            ax.set_xlim(low - pad, high + pad)
            ax.set_ylim(low - pad, high + pad)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("Actual PM2.5 (µg/m3)")
            ax.set_ylabel("Predicted PM2.5 (µg/m3)")
            ax.set_title(f"{split.title()}, horizon {step}")
            for actual_value, predicted_value in zip(actual, predicted):
                rows.append(
                    {
                        "split": split,
                        "horizon_step": step,
                        "actual_ug_m3": actual_value,
                        "prediction_ug_m3": predicted_value,
                        "target_valid": True,
                    }
                )
    title = "Model C predictions vs actuals"
    decorate(fig, title, "Only masked-valid targets are plotted; R^2 is from the matching split and horizon in the metric CSV.")
    save_figure(fig, "fig16_scatter_pred_vs_actual", rows)


def plot_error_distribution(predictions: dict[tuple[str, str], pd.DataFrame]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
    rows: list[dict[str, Any]] = []
    for ax, variant in zip(axes, ("A", "B", "C")):
        frame = predictions[(variant, "test")]
        valid = frame["target_valid"].to_numpy() & np.isfinite(frame["target_ug_m3"].to_numpy(float))
        error = (
            frame.loc[valid, "prediction_ug_m3"].to_numpy(float)
            - frame.loc[valid, "target_ug_m3"].to_numpy(float)
        )
        p95_abs = float(np.quantile(np.abs(error), 0.95))
        median = float(np.median(error))
        counts, edges = np.histogram(error, bins=70)
        ax.hist(error, bins=edges, color=COLORS[variant], alpha=0.78, edgecolor="white", linewidth=0.25)
        ax.axvline(median, color="#111111", linestyle="-", linewidth=1.4, label=f"Median {median:.2f}")
        ax.axvline(-p95_abs, color="#D62728", linestyle="--", linewidth=1.3, label=f"±95th abs error ({p95_abs:.2f})")
        ax.axvline(p95_abs, color="#D62728", linestyle="--", linewidth=1.3)
        ax.set_title(f"Model {variant}")
        ax.set_xlabel("Signed error (prediction − actual, µg/m3)")
        ax.legend(loc="best")
        for left, right, count in zip(edges[:-1], edges[1:], counts):
            rows.append(
                {
                    "variant": variant,
                    "row_type": "histogram",
                    "bin_left": left,
                    "bin_right": right,
                    "count": int(count),
                    "statistic": "",
                    "value": "",
                }
            )
        rows.extend(
            [
                {"variant": variant, "row_type": "marker", "bin_left": "", "bin_right": "", "count": "", "statistic": "median_signed_error", "value": median},
                {"variant": variant, "row_type": "marker", "bin_left": "", "bin_right": "", "count": "", "statistic": "95th_percentile_absolute_error", "value": p95_abs},
                {"variant": variant, "row_type": "marker", "bin_left": "", "bin_right": "", "count": "", "statistic": "negative_95th_absolute_error", "value": -p95_abs},
            ]
        )
    axes[0].set_ylabel("Target count")
    title = "Test-set signed error distributions — models A, B and C"
    decorate(fig, title, "Targets are masked-valid; red dashed markers show the signed ±95th percentile absolute-error bounds.")
    save_figure(
        fig,
        "fig17_error_distribution",
        rows,
    )


def plot_losses() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.3), sharey=False)
    rows: list[dict[str, Any]] = []
    for ax, variant in zip(axes, ("A", "B", "C")):
        folder = VARIANT_FOLDERS[variant]
        curves = read_csv(PHASE_DIR / folder / "loss_curves.csv")
        config = json.loads((PHASE_DIR / folder / "config.json").read_text(encoding="utf-8"))
        best_epoch = int(config["best_epoch"])
        ax.plot(curves["epoch"], curves["train_loss"], color="#4C78A8", label="Train")
        ax.plot(curves["epoch"], curves["val_loss"], color="#E45756", label="Validation")
        ax.axvline(best_epoch, color="#333333", linestyle=":", linewidth=1.3, label=f"Best epoch {best_epoch}")
        ax.set_title(f"Variant {variant}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("masked loss (standardized target space)")
        ax.legend(loc="best")
        for _, row in curves.iterrows():
            rows.append(
                {
                    "variant": variant,
                    "epoch": int(row["epoch"]),
                    "train_loss": row["train_loss"],
                    "validation_loss": row["val_loss"],
                    "best_validation_epoch": best_epoch,
                    "weather_mode": WEATHER_MODE,
                }
            )
    title = "Training and validation loss curves"
    decorate(
        fig,
        title,
        "A, B and C use different standardized spaces; C training targets are clipped while validation targets are not.",
    )
    save_figure(fig, "fig18_loss_curves_all", rows)


def evaluate_train_mae(variant: str) -> tuple[float, int]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; train-set figure requires the requested CUDA eval pass.")
    folder = VARIANT_FOLDERS[variant]
    output_dir = PHASE_DIR / folder
    data_dir = VARIANT_DATA_DIRS[variant]
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    if config["device"] != "cuda" or int(config["seed"]) != 42:
        raise ValueError(f"Unexpected run device/seed in {output_dir / 'config.json'}")
    transform = config["target_transform"]
    checkpoint = torch.load(output_dir / "best.pt", map_location="cpu")
    model = WindGatedSTGNN.from_config(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda")
    model.to(device)
    model.eval()
    dataset = HandoffDataset(data_dir, "train")
    loader = DataLoader(
        dataset,
        batch_size=int(config["hyperparameters"]["batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for x, adjacency, future_meteo, _, _ in loader:
            prediction = model(
                x.to(device, non_blocking=True),
                adjacency.to(device, non_blocking=True),
                future_meteo.to(device, non_blocking=True),
            )
            predictions.append(prediction.detach().cpu().numpy())
    prediction_raw = inverse_transform(
        np.concatenate(predictions),
        variant,
        float(transform["mean"]),
        float(transform["std"]),
    )
    split_dir = Path(data_dir) / "train"
    target_raw = np.load(split_dir / "Y_target_raw.npy", mmap_mode="r")
    mask = np.load(split_dir / "Y_mask.npy", mmap_mode="r") > 0
    valid = mask & np.isfinite(target_raw)
    if prediction_raw.shape != target_raw.shape:
        raise ValueError(f"{variant} train prediction/target shapes differ")
    error = prediction_raw[valid] - np.asarray(target_raw[valid])
    if not np.isfinite(error).all():
        raise ValueError(f"{variant} train evaluation produced non-finite valid errors")
    return float(np.abs(error).mean()), int(valid.sum())


def plot_generalization_gap(metrics: pd.DataFrame) -> None:
    train_values: dict[str, tuple[float, int]] = {
        variant: evaluate_train_mae(variant) for variant in ("A", "B", "C")
    }
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(3)
    width = 0.24
    rows: list[dict[str, Any]] = []
    for split_index, split in enumerate(("train", "validation", "test")):
        values = []
        for variant in ("A", "B", "C"):
            if split == "train":
                value, n = train_values[variant]
            else:
                value = metric_value(metrics, split, variant, "overall", "all_valid", "mae")
                n = metric_n(metrics, split, variant, "overall", "all_valid")
            values.append(value)
            rows.append(
                {
                    "split": split,
                    "variant": variant,
                    "checkpoint": "best validation-loss checkpoint",
                    "evaluation_mode": "eval",
                    "device": "cuda",
                    "n": n,
                    "mae_ug_m3": value,
                }
            )
        bars = ax.bar(
            x + (split_index - 1) * width,
            values,
            width,
            label=split.title(),
            color=[COLORS[variant] for variant in ("A", "B", "C")],
            alpha=(1.0, 0.8, 0.58)[split_index],
            edgecolor="black",
            linewidth=0.3,
        )
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.2f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=10,
            )
    ax.set_xticks(x, ["A", "B", "C"])
    ax.set_xlabel("Variant")
    ax.set_ylabel("MAE (µg/m3)")
    ax.legend()
    title = "Generalization gap: train vs validation vs test MAE"
    decorate(fig, title, "Train MAE uses each saved best checkpoint in eval mode on CUDA; every split is masked-valid.")
    save_figure(fig, "fig19_generalization_gap", rows)


def plot_distribution(raw: pd.DataFrame) -> None:
    phase_data = Path(VARIANT_DATA_DIRS["A"])
    split_times = {}
    for split in ("train", "validation", "test"):
        nanos = np.load(phase_data / split / "timestamps_target_start.npy", mmap_mode="r")
        split_times[split] = pd.to_datetime(nanos, unit="ns", utc=True).tz_localize(None)
    raw = raw.copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    raw["station_id"] = raw["station_id"].astype(int)
    stations = sorted(raw["station_id"].unique())
    split_colors = {"train": "#4C78A8", "validation": "#F58518", "test": "#E45756"}
    fig, ax = plt.subplots(figsize=(14, 6))
    positions = []
    values = []
    box_colors = []
    rows: list[dict[str, Any]] = []
    base_positions = np.arange(len(stations))
    offsets = {"train": -0.24, "validation": 0, "test": 0.24}
    for split in ("train", "validation", "test"):
        timestamps = split_times[split]
        selected = raw.loc[raw["timestamp"].isin(timestamps)]
        for station in stations:
            samples = selected.loc[
                (selected["station_id"] == station) & selected["pm25"].notna(), "pm25"
            ].to_numpy(float)
            if samples.size == 0:
                raise ValueError(f"No raw PM2.5 values for {split}, station {station}")
            positions.append(float(base_positions[stations.index(station)] + offsets[split]))
            values.append(samples)
            box_colors.append(split_colors[split])
            rows.extend(
                {
                    "split": split,
                    "station_id": station,
                    "pm25_ug_m3": value,
                }
                for value in samples
            )
    boxes = ax.boxplot(
        values,
        positions=positions,
        widths=0.2,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.1},
    )
    for box, color in zip(boxes["boxes"], box_colors):
        box.set_facecolor(color)
        box.set_alpha(0.78)
    ax.set_xticks(base_positions, [str(station) for station in stations])
    ax.set_xlabel("Station ID")
    ax.set_ylabel("Raw PM2.5 (µg/m3)")
    ax.legend(
        handles=[Patch(facecolor=split_colors[s], label=s.title()) for s in ("train", "validation", "test")],
        loc="best",
    )
    title = "Raw PM2.5 distribution by split and station"
    decorate(fig, title, "Split assignment uses saved target-start timestamps; test covers the monsoon period.")
    save_figure(fig, "fig20_pm25_distribution", rows)


def plot_dashboard(metrics: pd.DataFrame, predictions: dict[tuple[str, str], pd.DataFrame]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.27))
    methods = ("A", "B", "C", "same_hour_yesterday", "persistence")
    dashboard_rows: list[dict[str, Any]] = []

    ax = axes[0, 0]
    x = np.arange(len(methods))
    width = 0.34
    for split_index, split in enumerate(SPLITS):
        offset = (split_index - 0.5) * width
        values = []
        for method in methods:
            scope = "yesterday_observed" if method == "same_hour_yesterday" else "all_valid"
            value = metric_value(metrics, split, method, "overall", scope, "mae")
            values.append(value)
            dashboard_rows.append(
                {
                    "panel": "overall_mae",
                    "split": split,
                    "method": method,
                    "scope": scope,
                    "metric": "mae",
                    "value": value,
                    "n": metric_n(metrics, split, method, "overall", scope),
                }
            )
        ax.bar(
            x + offset,
            values,
            width,
            color=[COLORS[method] for method in methods],
            alpha=1.0 if split == "validation" else 0.58,
            edgecolor="black",
            linewidth=0.25,
            label=split.title(),
        )
    ax.set_xticks(x, ["A", "B", "C", "Yesterday", "Persistence"], rotation=20, ha="right")
    ax.set_ylabel("MAE (µg/m3)")
    ax.set_title("Overall MAE")
    ax.legend()

    ax = axes[0, 1]
    for split_index, split in enumerate(SPLITS):
        offset = (split_index - 0.5) * width
        values = []
        for method in methods:
            scope = "yesterday_observed" if method == "same_hour_yesterday" else "all_valid"
            value = metric_value(metrics, split, method, "overall", scope, "r2")
            values.append(value)
            dashboard_rows.append(
                {
                    "panel": "overall_r2",
                    "split": split,
                    "method": method,
                    "scope": scope,
                    "metric": "r2",
                    "value": value,
                    "n": metric_n(metrics, split, method, "overall", scope),
                }
            )
        ax.bar(
            x + offset,
            values,
            width,
            color=[COLORS[method] for method in methods],
            alpha=1.0 if split == "validation" else 0.58,
            edgecolor="black",
            linewidth=0.25,
            label=split.title(),
        )
    ax.set_xticks(x, ["A", "B", "C", "Yesterday", "Persistence"], rotation=20, ha="right")
    ax.set_ylabel("R^2 (unitless)")
    ax.set_title("Overall R^2")
    ax.axhline(0, color="black", linewidth=0.8)

    ax = axes[1, 0]
    for split in SPLITS:
        values = []
        for method in ("C", "same_hour_yesterday"):
            series = [
                metric_value(
                    metrics,
                    split,
                    method,
                    "horizon",
                    f"{step}|yesterday_observed",
                    "mae",
                )
                for step in range(1, 25)
            ]
            ax.plot(
                range(1, 25),
                series,
                color=COLORS[method],
                linestyle="-" if split == "validation" else "--",
                linewidth=1.4,
                label=f"{DISPLAY_NAMES[method]} / {split}",
            )
            for step, value in enumerate(series, start=1):
                scope_value = f"{step}|yesterday_observed"
                dashboard_rows.append(
                    {
                        "panel": "horizon_mae",
                        "split": split,
                        "method": method,
                        "scope": "yesterday_observed",
                        "horizon_step": step,
                        "metric": "mae",
                        "value": value,
                        "n": metric_n(metrics, split, method, "horizon", scope_value),
                    }
                )
    ax.set_xlabel("Horizon step (hour)")
    ax.set_ylabel("MAE (µg/m3)")
    ax.set_title("Horizon MAE: C vs yesterday")
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.legend(fontsize=10)

    ax = axes[1, 1]
    frame = split_frame(predictions, "test")
    frame = frame.loc[
        (frame["station_id"] == sorted(frame["station_id"].unique())[0])
        & (frame["horizon_step"] == 1)
    ].sort_values("timestamp_utc")
    valid = frame["target_valid"]
    baseline_valid = valid & frame["yesterday_observed"]
    ax.plot(frame["timestamp_utc"], frame["target_ug_m3"].where(valid), color="#111111", linewidth=1.0, label="Actual")
    ax.plot(frame["timestamp_utc"], frame["model_C_ug_m3"].where(valid), color=COLORS["C"], linewidth=1.0, label="Model C")
    ax.plot(
        frame["timestamp_utc"],
        frame["same_hour_yesterday_ug_m3"].where(baseline_valid),
        color=COLORS["same_hour_yesterday"],
        linestyle="--",
        linewidth=0.9,
        label="Yesterday",
    )
    ax.set_title(f"Test horizon-1 time series — station {int(frame['station_id'].iloc[0])}")
    ax.set_ylabel("PM2.5 (µg/m3)")
    ax.set_xlabel("Target time (UTC)")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.legend(fontsize=10)
    for _, item in frame.iterrows():
        for series, column, valid_point in (
            ("actual", "target_ug_m3", bool(item["target_valid"])),
            ("model_C", "model_C_ug_m3", bool(item["target_valid"])),
            (
                "same_hour_yesterday",
                "same_hour_yesterday_ug_m3",
                bool(item["target_valid"] and item["yesterday_observed"]),
            ),
        ):
            dashboard_rows.append(
                {
                    "panel": "test_timeseries",
                    "split": "test",
                    "station_id": int(item["station_id"]),
                    "timestamp_utc": item["timestamp_utc"].isoformat(),
                    "method": series,
                    "value": item[column] if valid_point else np.nan,
                    "target_valid": bool(item["target_valid"]),
                }
            )

    title = "Phase 2 summary dashboard"
    decorate(
        fig,
        title,
        "Same-hour-yesterday bars use the observed-yesterday subset; line-style distinguishes split in horizon MAE.",
    )
    save_figure(fig, "fig21_summary_dashboard", dashboard_rows)


def write_readme() -> None:
    figure_lines = [
        ("fig01_overall_mae", "Overall MAE, grouped validation/test; same-hour-yesterday observed-only.", "validation and test", "A/B/C and baselines"),
        ("fig02_overall_rmse", "Overall RMSE, grouped validation/test; same-hour-yesterday observed-only.", "validation and test", "A/B/C and baselines"),
        ("fig03_overall_r2", "Overall R^2, grouped validation/test; same-hour-yesterday observed-only.", "validation and test", "A/B/C and baselines"),
        ("fig04_yesterday_observed_subset", "MAE, RMSE and R^2 on identical yesterday-observed targets.", "validation and test", "A/B/C and same-hour-yesterday"),
        ("fig05_per_station_mae", "Per-station MAE on the yesterday-observed matched subset.", "validation and test", "A/B/C and same-hour-yesterday"),
        ("fig06_per_station_r2", "Per-station R^2, including negative values, on the matched subset.", "validation and test", "A/B/C and same-hour-yesterday"),
        ("fig07_per_horizon_mae", "Per-horizon MAE on the yesterday-observed matched subset.", "validation and test", "A/B/C, same-hour-yesterday, persistence"),
        ("fig08_per_horizon_rmse", "Per-horizon RMSE on the yesterday-observed matched subset.", "validation and test", "A/B/C, same-hour-yesterday, persistence"),
        ("fig09_per_horizon_r2", "Per-horizon R^2 on the yesterday-observed matched subset.", "validation and test", "A/B/C, same-hour-yesterday, persistence"),
        ("fig10_horizon_group_summary", "Horizon-group MAE and R^2, Model C vs same-hour-yesterday.", "validation and test", "C and same-hour-yesterday"),
        ("fig11_timeseries_validation", "Horizon-1 five-station time series; masked targets have gaps.", "validation", "A/B/C and same-hour-yesterday"),
        ("fig12_timeseries_test", "Horizon-1 five-station time series; masked targets have gaps.", "test", "A/B/C and same-hour-yesterday"),
        ("fig13_zoom_validation", "Seven-day peak window, horizons 1 and 24, by station.", "validation", "C and same-hour-yesterday"),
        ("fig14_zoom_test", "Seven-day peak window, horizons 1 and 24, by station.", "test", "C and same-hour-yesterday"),
        ("fig15_rolling_mae", "Rolling 24-hour masked-valid horizon-1 MAE with split boundary.", "validation and test", "C and same-hour-yesterday"),
        ("fig16_scatter_pred_vs_actual", "Model C predicted vs actual at horizons 1 and 24; alpha points and R^2.", "validation and test", "C"),
        ("fig17_error_distribution", "Test signed-error histograms with median and absolute-error 95th percentile.", "test", "A/B/C"),
        ("fig18_loss_curves_all", "Train/validation standardized masked loss and best-epoch markers.", "train and validation", "A/B/C"),
        ("fig19_generalization_gap", "Masked-valid raw-unit MAE using best checkpoint in eval mode.", "train, validation and test", "A/B/C"),
        ("fig20_pm25_distribution", "Raw PM2.5 distribution by station and saved split target timestamps.", "train, validation and test", "raw observations"),
        ("fig21_summary_dashboard", "A4-landscape summary of overall metrics, horizon MAE and one test series.", "validation and test", "A/B/C and baselines"),
    ]
    lines = [
        "# Phase 2 figures",
        "",
        f"Weather mode: **{WEATHER_MODE}**, seed 42. Each PNG is 200 dpi on a white background and has a same-stem CSV containing the plotted values.",
        "",
        "Command to regenerate all figures and per-figure CSVs:",
        "",
        "```powershell",
        r".\.venv\Scripts\python.exe scripts\make_phase2_figures.py",
        "```",
        "",
        "Figures:",
    ]
    for stem, description, split, variant in figure_lines:
        lines.append(
            f"- `{stem}.png` — {description} Split: {split}; variant: {variant}; seed: 42. Data: `{stem}.csv`."
        )
    lines.extend(
        [
            "",
            "Overall metric values are read from `metrics_mae_rmse_r2.csv`; the script stops if prediction-derived overall MAE, RMSE or R^2 differs from that file by more than 1e-6. Masked-invalid targets are not scored.",
            "",
        ]
    )
    (FIGURE_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    raise RuntimeError(
        "This legacy generator includes test-split figures and is disabled. "
        "Use the validation-only figure generator for development outputs."
    )

    if FIGURE_DIR.exists():
        expected_files = {"README.md"} | {
            f"{stem}.{extension}"
            for stem in FIGURE_STEMS
            for extension in ("png", "csv")
        }
        existing = {path.name for path in FIGURE_DIR.iterdir()}
        unexpected = sorted(existing - expected_files)
        if unexpected:
            raise FileExistsError(
                f"{FIGURE_DIR} contains files outside this generator's outputs: {unexpected}"
            )
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    metrics, predictions, raw = load_inputs()
    validate_overall_metrics(metrics, predictions)
    plot_overall_and_subset(metrics)
    plot_station_metrics(metrics, "mae", "fig05_per_station_mae")
    plot_station_metrics(metrics, "r2", "fig06_per_station_r2")
    plot_horizon_metrics(metrics, "mae", "fig07_per_horizon_mae")
    plot_horizon_metrics(metrics, "rmse", "fig08_per_horizon_rmse")
    plot_horizon_metrics(metrics, "r2", "fig09_per_horizon_r2")
    plot_horizon_groups(metrics)
    plot_timeseries(predictions, "validation")
    plot_timeseries(predictions, "test")
    plot_zoom(predictions, "validation")
    plot_zoom(predictions, "test")
    plot_rolling_mae(predictions)
    plot_scatter(predictions, metrics)
    plot_error_distribution(predictions)
    plot_losses()
    plot_generalization_gap(metrics)
    plot_distribution(raw)
    plot_dashboard(metrics, predictions)
    write_readme()
    pngs = sorted(FIGURE_DIR.glob("fig*.png"))
    csvs = sorted(FIGURE_DIR.glob("fig*.csv"))
    if len(pngs) != 21 or len(csvs) != 21:
        raise RuntimeError(f"Expected 21 PNGs and 21 CSVs, found {len(pngs)} and {len(csvs)}")
    print(f"Created {len(pngs)} PNG figures, {len(csvs)} companion CSVs, and README.md.")
    print(f"Output directory: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
