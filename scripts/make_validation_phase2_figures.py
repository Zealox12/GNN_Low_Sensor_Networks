import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.report_phase2_extra_metrics import WEATHER_LSTM, WEATHER_ORACLE
from config import RESULTS_DIR
from src.engine.handoff_dataset import HandoffDataset, require_development_split
from src.engine.target_transforms import inverse_transform
from src.models.wind_gated_stgnn import WindGatedSTGNN

METRICS_PATH = PROJECT_ROOT / "results" / "phase2" / "extra_metrics.csv"
FIGURE_DIR = RESULTS_DIR / "phase2" / "figures"
COLORS = {
    "A": "#4477AA",
    "B": "#EE6677",
    "C": "#228833",
    "same-hour-yesterday": "#777777",
    "persistence": "#AA3377",
}
SEED_SUMMARY_LABEL = f"{WEATHER_ORACLE}, seeds 42–44"
SEED42_LABEL = f"{WEATHER_ORACLE}, seed 42"


def metric_value(
    frame: pd.DataFrame,
    variant: str,
    method: str,
    metric: str,
    weather_mode: str = WEATHER_ORACLE,
    scope: str = "overall",
    scope_value: str = "",
    aggregation: str = "seed_mean",
    ablation: str = "none",
) -> float:
    selected = frame[
        (frame["variant"] == variant)
        & (frame["method"] == method)
        & (frame["metric"] == metric)
        & (frame["weather_mode"] == weather_mode)
        & (frame["scope"] == scope)
        & (frame["scope_value"].fillna("") == scope_value)
        & (frame["aggregation"] == aggregation)
        & (frame["ablation"] == ablation)
        & (frame["baseline"].fillna("") == "")
    ]
    if selected.empty:
        return float("nan")
    return float(selected.iloc[0]["value"])


def save_figure(fig: plt.Figure, path: Path) -> None:
    if path.exists():
        print(f"figure_exists_preserved={path}")
        plt.close(fig)
        return
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_overall_metrics(metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    metric_specs = (
        ("mae", "MAE (µg/m³)"),
        ("rmse", "RMSE (µg/m³)"),
        ("r2", "R²"),
    )
    methods = ("A", "B", "C", "same_hour_yesterday", "last_observed_persistence")
    labels = ("A", "B", "C", "same-hour-yesterday\n(observed subset)", "persistence")
    for axis, (metric, title) in zip(axes, metric_specs):
        values: list[float] = []
        errors: list[float] = []
        for method in methods:
            variant = method if method in {"A", "B", "C"} else "C"
            actual_method = (
                "model"
                if method in {"A", "B", "C"}
                else "same_hour_yesterday"
                if method == "same_hour_yesterday"
                else "last_observed_persistence"
            )
            aggregate = metrics[
                (metrics["variant"] == variant)
                & (metrics["method"] == actual_method)
                & (metrics["metric"] == metric)
                & (metrics["scope"] == "overall")
                & (metrics["weather_mode"] == WEATHER_ORACLE)
                & (metrics["ablation"] == "none")
                & (metrics["aggregation"].isin(["seed_mean", "seed_std"]))
            ]
            mean_row = aggregate[aggregate["aggregation"] == "seed_mean"]
            std_row = aggregate[aggregate["aggregation"] == "seed_std"]
            values.append(float(mean_row.iloc[0]["value"]) if not mean_row.empty else float("nan"))
            errors.append(float(std_row.iloc[0]["value"]) if not std_row.empty else 0.0)
        bar_colors = [
            COLORS[label] if label in COLORS else COLORS["same-hour-yesterday"]
            for label in ("A", "B", "C", "same-hour-yesterday", "persistence")
        ]
        bars = axis.bar(
            np.arange(len(labels)),
            values,
            yerr=errors,
            capsize=4,
            color=bar_colors,
            alpha=0.9,
        )
        axis.set_xticks(np.arange(len(labels)), labels, rotation=15, ha="right")
        axis.set_ylabel(title)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, values):
            if np.isfinite(value):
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
    fig.suptitle(f"Validation metrics, mean ± sample SD — {SEED_SUMMARY_LABEL}")
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "validation_overall_metrics_seed_summary.png")


def plot_ablation_and_weather(metrics: pd.DataFrame) -> None:
    setups = [
        ("A", "none", WEATHER_ORACLE, "A"),
        ("B", "none", WEATHER_ORACLE, "B"),
        ("C", "none", WEATHER_ORACLE, "C"),
        ("C", "no_graph", WEATHER_ORACLE, "C / no graph"),
        ("C", "no_temporal_attention", WEATHER_ORACLE, "C / no attention"),
        ("C", "no_future_weather", WEATHER_ORACLE, "C / no future weather"),
        ("C", "mse_loss", WEATHER_ORACLE, "C / MSE"),
        ("B", "none", WEATHER_LSTM, "B / weather LSTM"),
        ("C", "none", WEATHER_LSTM, "C / weather LSTM"),
    ]
    fig, axis = plt.subplots(figsize=(13, 5))
    values: list[float] = []
    errors: list[float] = []
    labels: list[str] = []
    colors: list[str] = []
    for variant, ablation, weather, label in setups:
        mean = metric_value(
            metrics, variant, "model", "mae", weather,
            aggregation="seed_mean", ablation=ablation,
        )
        std = metric_value(
            metrics, variant, "model", "mae", weather,
            aggregation="seed_std", ablation=ablation,
        )
        values.append(mean)
        errors.append(std)
        labels.append(label)
        colors.append(COLORS[variant])
    bars = axis.bar(np.arange(len(labels)), values, yerr=errors, capsize=3, color=colors)
    axis.set_xticks(np.arange(len(labels)), labels, rotation=20, ha="right")
    axis.set_ylabel("Validation MAE (µg/m³)")
    axis.set_title(
        "Validation MAE across main runs, ablations, and weather modes — "
        "oracle future weather (ERA5 actuals) and predicted future weather (weather LSTM), seeds 42–44"
    )
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        if np.isfinite(value):
            axis.annotate(
                f"{value:.3f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    fig.tight_layout()
    save_figure(
        fig, FIGURE_DIR / "validation_ablation_weather_mae_corrected.png"
    )


def plot_horizon_curves(metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for metric, axis, ylabel in (
        ("mae", axes[0], "MAE (µg/m³)"),
        ("r2", axes[1], "R²"),
    ):
        for variant in ("A", "B", "C"):
            rows = metrics[
                (metrics["variant"] == variant)
                & (metrics["method"] == "model")
                & (metrics["metric"] == metric)
                & (metrics["scope"] == "horizon")
                & (metrics["weather_mode"] == WEATHER_ORACLE)
                & (metrics["ablation"] == "none")
                & (metrics["aggregation"] == "seed_mean")
            ].sort_values("scope_value", key=lambda values: values.astype(int))
            errors = metrics[
                (metrics["variant"] == variant)
                & (metrics["method"] == "model")
                & (metrics["metric"] == metric)
                & (metrics["scope"] == "horizon")
                & (metrics["weather_mode"] == WEATHER_ORACLE)
                & (metrics["ablation"] == "none")
                & (metrics["aggregation"] == "seed_std")
            ].sort_values("scope_value", key=lambda values: values.astype(int))
            axis.errorbar(
                rows["scope_value"].astype(int),
                rows["value"].astype(float),
                yerr=errors["value"].astype(float),
                color=COLORS[variant],
                marker="o",
                markersize=3,
                linewidth=1.5,
                capsize=2,
                label=variant,
            )
        for method, label, color in (
            ("same_hour_yesterday", "same-hour-yesterday (observed subset)", COLORS["same-hour-yesterday"]),
            ("last_observed_persistence", "last-observed persistence", COLORS["persistence"]),
        ):
            rows = metrics[
                (metrics["variant"] == "C")
                & (metrics["method"] == method)
                & (metrics["metric"] == metric)
                & (metrics["scope"] == "horizon")
                & (metrics["weather_mode"] == WEATHER_ORACLE)
                & (metrics["ablation"] == "none")
                & (metrics["aggregation"] == "seed_mean")
            ].sort_values("scope_value", key=lambda values: values.astype(int))
            axis.plot(
                rows["scope_value"].astype(int),
                rows["value"].astype(float),
                color=color,
                linestyle="--",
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
    fig.suptitle(f"Validation horizon profiles — {SEED_SUMMARY_LABEL}")
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "validation_horizon_curves_seed_summary.png")


def plot_validation_timeseries() -> None:
    frames = {}
    for variant in ("A", "B", "C"):
        path = (
            PROJECT_ROOT
            / "results"
            / "phase2"
            / variant
            / "seed_42"
            / "validation_predictions.csv"
        )
        variant_frame = pd.read_csv(path)
        variant_frame = variant_frame.loc[
            variant_frame["horizon_step"] == 1
        ].copy()
        variant_frame["timestamp_utc"] = pd.to_datetime(
            variant_frame["timestamp_utc"], utc=True
        )
        variant_frame["target_valid"] = variant_frame["target_valid"].astype(bool)
        frames[variant] = variant_frame
    frame = frames["C"]
    stations = sorted(frame["station_id"].astype(str).unique())
    fig, axes = plt.subplots(len(stations), 1, figsize=(15, 13), sharex=True)
    for axis, station in zip(axes, stations):
        station_rows = frame.loc[frame["station_id"].astype(str) == station].copy()
        actuals = station_rows["target_ug_m3"].where(station_rows["target_valid"])
        axis.plot(
            station_rows["timestamp_utc"],
            actuals,
            color="black",
            linewidth=0.9,
            label="Actual",
        )
        for variant, alpha in (("A", 0.45), ("B", 0.55), ("C", 1.0)):
            predictions = frames[variant].loc[
                frames[variant]["station_id"].astype(str) == station
            ]
            axis.plot(
                predictions["timestamp_utc"],
                predictions["prediction_ug_m3"].where(predictions["target_valid"]),
                color=COLORS[variant],
                linewidth=0.8,
                alpha=alpha,
                label=f"Model {variant}",
            )
        axis.plot(
            station_rows["timestamp_utc"],
            station_rows["same_hour_yesterday_ug_m3"].where(
                station_rows["target_valid"]
            ),
            color=COLORS["same-hour-yesterday"],
            linestyle="--",
            linewidth=0.8,
            label="Same-hour-yesterday",
        )
        axis.set_ylabel(f"{station}\nµg/m³")
        axis.grid(alpha=0.2)
    axes[0].legend(loc="upper right", ncol=5, fontsize=8)
    axes[-1].set_xlabel("Target timestamp (UTC)")
    fig.suptitle(f"Validation horizon-1 time series — {SEED42_LABEL}")
    fig.tight_layout()
    save_figure(
        fig,
        FIGURE_DIR / "validation_timeseries_all_variants_horizon1_corrected.png",
    )


def plot_loss_curves() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    for axis, variant in zip(axes, ("A", "B", "C")):
        run_dir = PROJECT_ROOT / "results" / "phase2" / variant / "seed_42"
        curve = pd.read_csv(run_dir / "loss_curves.csv")
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        axis.plot(curve["epoch"], curve["train_loss"], label="Train")
        axis.plot(curve["epoch"], curve["val_loss"], label="Validation")
        axis.axvline(
            int(config["best_epoch"]),
            color="black",
            linestyle=":",
            label=f"Best epoch {config['best_epoch']}",
        )
        axis.set_title(f"Variant {variant}")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Masked loss (standardized target space)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle(
        "Main-run loss curves — oracle future weather (ERA5 actuals), seed 42. "
        "A, B and C use different standardized spaces; C training targets are "
        "clipped while validation targets are not."
    )
    fig.tight_layout()
    save_figure(fig, FIGURE_DIR / "validation_loss_curves_corrected.png")


def calculate_train_metrics() -> list[dict[str, Any]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the train-versus-validation evaluation")
    device = torch.device("cuda")
    print(f"evaluation_device={device} device_name={torch.cuda.get_device_name(device)}")
    results: list[dict[str, Any]] = []
    for variant in ("A", "B", "C"):
        for seed in (42, 43, 44):
            run_dir = PROJECT_ROOT / "results" / "phase2" / variant / f"seed_{seed}"
            config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            checkpoint = torch.load(run_dir / "best.pt", map_location="cpu")
            model = WindGatedSTGNN.from_config(checkpoint["model_config"])
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(device)
            model.eval()
            data_dir = Path(config["data_dir"])
            transform = config["target_transform"]
            mean, std = float(transform["mean"]), float(transform["std"])
            if transform["variant"] != variant:
                raise ValueError(f"variant mismatch in {run_dir}")
            dataset = HandoffDataset(
                data_dir, require_development_split("train")
            )
            loader = DataLoader(
                dataset,
                batch_size=32,
                shuffle=False,
                num_workers=0,
                pin_memory=True,
            )
            predictions: list[np.ndarray] = []
            masks: list[np.ndarray] = []
            with torch.no_grad():
                for x, adjacency, future_meteo, _, mask in loader:
                    prediction = model(
                        x.to(device, non_blocking=True),
                        adjacency.to(device, non_blocking=True),
                        None
                        if model.use_weather_lstm
                        else future_meteo.to(device, non_blocking=True),
                    )
                    predictions.append(prediction.cpu().numpy())
                    masks.append(mask.numpy())
            prediction_raw = inverse_transform(
                np.concatenate(predictions), variant, mean, std
            )
            target = np.load(data_dir / "train" / "Y_target_raw.npy", mmap_mode="r")
            valid = (np.concatenate(masks) > 0) & np.isfinite(target)
            if prediction_raw.shape != target.shape:
                raise ValueError(f"prediction/raw-target shape mismatch in {run_dir}")
            error = prediction_raw[valid].astype(np.float64) - np.asarray(target)[valid]
            train_mae = float(np.abs(error).mean())
            train_rmse = float(np.sqrt(np.square(error).mean()))
            actual = np.asarray(target)[valid].astype(np.float64)
            variance = np.square(actual - actual.mean()).sum()
            train_r2 = (
                float(1.0 - np.square(error).sum() / variance)
                if variance > 0
                else float("nan")
            )
            train_count = int(valid.sum())
            metrics_file = pd.read_csv(run_dir / "metrics.csv")
            validation_row = metrics_file.loc[
                (metrics_file["split"] == "validation")
                & (metrics_file["source"] == "model")
                & (metrics_file["subset"] == "all_valid")
                & (metrics_file["scope"] == "overall")
            ].iloc[0]
            results.extend(
                (
                    {
                        "variant": variant,
                        "seed": seed,
                        "split": "train",
                        "n": train_count,
                        "mae_ug_m3": train_mae,
                        "rmse_ug_m3": train_rmse,
                        "r2": train_r2,
                    },
                    {
                        "variant": variant,
                        "seed": seed,
                        "split": "validation",
                        "n": int(validation_row["count"]),
                        "mae_ug_m3": float(validation_row["mae_ug_m3"]),
                        "rmse_ug_m3": float(validation_row["rmse_ug_m3"]),
                        "r2": float(validation_row["r2"]),
                    },
                )
            )
            print(
                f"train_eval variant={variant} seed={seed} "
                f"mae={train_mae:.4f} n={train_count}"
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return results


def plot_generalization_gap(rows: list[dict[str, Any]] | None) -> None:
    output_path = FIGURE_DIR / "train_validation_metrics.csv"
    if rows is None:
        frame = pd.read_csv(output_path)
    else:
        frame = pd.DataFrame(rows)
        if not output_path.exists():
            frame.to_csv(output_path, index=False)
    fig, axis = plt.subplots(figsize=(9, 5))
    positions = np.arange(3)
    width = 0.34
    for offset, split, label in ((-width / 2, "train", "Train"), (width / 2, "validation", "Validation")):
        means: list[float] = []
        deviations: list[float] = []
        for variant in ("A", "B", "C"):
            values = frame.loc[
                (frame["variant"] == variant) & (frame["split"] == split),
                "mae_ug_m3",
            ].to_numpy(dtype=np.float64)
            means.append(float(values.mean()))
            deviations.append(float(values.std(ddof=1)))
        axis.bar(
            positions + offset,
            means,
            width,
            yerr=deviations,
            capsize=3,
            label=label,
            color=[COLORS["A"], COLORS["B"], COLORS["C"]],
            alpha=0.75 if split == "train" else 1.0,
        )
    axis.set_xticks(positions, ("A", "B", "C"))
    axis.set_xlabel("Variant")
    axis.set_ylabel("Masked MAE (µg/m³)")
    axis.set_title(
        "Best-checkpoint train vs validation MAE — oracle future weather "
        "(ERA5 actuals), seeds 42–44; mean ± sample SD"
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    save_figure(
        fig, FIGURE_DIR / "train_validation_generalization_corrected.png"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create validation-only Phase 2 figures and train generalization checks."
    )
    parser.parse_args()
    if not METRICS_PATH.is_file():
        raise FileNotFoundError(
            f"Run scripts/report_phase2_extra_metrics.py first: {METRICS_PATH}"
        )
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(METRICS_PATH, low_memory=False)
    if set(metrics["split"].astype(str)) != {"validation"}:
        raise ValueError("The extra metrics table contains a non-validation split")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    plot_overall_metrics(metrics)
    plot_ablation_and_weather(metrics)
    plot_horizon_curves(metrics)
    plot_validation_timeseries()
    plot_loss_curves()
    generalization_csv = FIGURE_DIR / "train_validation_metrics.csv"
    train_metrics = None if generalization_csv.is_file() else calculate_train_metrics()
    plot_generalization_gap(train_metrics)
    print(f"figures={FIGURE_DIR}")


if __name__ == "__main__":
    main()
