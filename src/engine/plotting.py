from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_node_predictions(batch_idx: int, preds: torch.Tensor, y_true: torch.Tensor, var: torch.Tensor = None, out_path: str = 'prediction.png'):
    """Simple plotting: show predictions vs true for all nodes as scatter; error bars from var if provided."""
    preds = preds.cpu().numpy()
    y_true = y_true.cpu().numpy()
    if var is not None:
        var = var.cpu().numpy()

    num_nodes = preds.shape[0]
    nodes = np.arange(num_nodes)

    plt.figure(figsize=(10, 4))
    plt.errorbar(nodes, preds.flatten(), yerr=(np.sqrt(var.flatten()) if var is not None else None), fmt='o', label='pred')
    plt.scatter(nodes, y_true.flatten(), color='red', label='true')
    plt.xlabel('node')
    plt.ylabel('value')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _validation_plot_arrays(
    target: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_values = np.asarray(target, dtype=np.float64)
    prediction_values = np.asarray(prediction, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool).copy()
    if not (
        target_values.shape == prediction_values.shape == mask.shape
        and target_values.ndim == 3
    ):
        raise ValueError(
            "validation plots require matching (samples, horizons, stations) arrays"
        )
    mask &= np.isfinite(target_values)
    if np.any(mask & ~np.isfinite(prediction_values)):
        raise ValueError("non-finite prediction found for a valid validation target")
    return target_values, prediction_values, mask


def plot_validation_station_metrics(
    target: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
    station_ids: list[str],
    figures_dir: Path,
    seed: int,
) -> Path:
    target_values, prediction_values, mask = _validation_plot_arrays(
        target, prediction, valid
    )
    if len(station_ids) != target_values.shape[2]:
        raise ValueError(
            "station_ids length must match the validation station dimension"
        )
    figures_dir.mkdir(parents=True, exist_ok=True)

    station_mae: list[float] = []
    station_r2: list[float] = []
    for station_index in range(target_values.shape[2]):
        station_mask = mask[:, :, station_index]
        observed = target_values[:, :, station_index][station_mask]
        predicted = prediction_values[:, :, station_index][station_mask]
        station_mae.append(
            float(np.mean(np.abs(predicted - observed)))
            if observed.size
            else float("nan")
        )
        denominator = (
            float(np.square(observed - observed.mean()).sum())
            if observed.size
            else 0.0
        )
        station_r2.append(
            float(1.0 - np.square(predicted - observed).sum() / denominator)
            if denominator > 0
            else float("nan")
        )

    positions = np.arange(len(station_ids))
    width = 0.38
    figure, mae_axis = plt.subplots(figsize=(10, 5))
    r2_axis = mae_axis.twinx()
    mae_bars = mae_axis.bar(
        positions - width / 2,
        station_mae,
        width,
        color="tab:blue",
        label="Masked MAE",
    )
    r2_bars = r2_axis.bar(
        positions + width / 2,
        station_r2,
        width,
        color="tab:orange",
        label="R2",
    )
    mae_axis.set_xticks(positions)
    mae_axis.set_xticklabels(station_ids)
    mae_axis.set_xlabel("Station")
    mae_axis.set_ylabel("Masked MAE (ug/m3)")
    r2_axis.set_ylabel("R2")
    mae_axis.set_title("Validation masked MAE and R2 by station")
    mae_axis.legend(
        [mae_bars, r2_bars],
        ["Masked MAE", "R2"],
        loc="best",
    )
    figure.tight_layout()
    output_path = figures_dir / f"validation_station_masked_mae_r2_seed_{seed}.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def plot_validation_horizon_mae(
    target: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
    step_hours: int,
    figures_dir: Path,
    seed: int,
) -> Path:
    target_values, prediction_values, mask = _validation_plot_arrays(
        target, prediction, valid
    )
    if step_hours < 1:
        raise ValueError("step_hours must be positive")
    figures_dir.mkdir(parents=True, exist_ok=True)
    horizon_mae: list[float] = []
    for horizon_index in range(target_values.shape[1]):
        horizon_mask = mask[:, horizon_index, :]
        errors = (
            prediction_values[:, horizon_index, :]
            - target_values[:, horizon_index, :]
        )[horizon_mask]
        horizon_mae.append(
            float(np.mean(np.abs(errors))) if errors.size else float("nan")
        )

    horizon_hours = (np.arange(target_values.shape[1]) + 1) * step_hours
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(horizon_hours, horizon_mae, marker="o")
    axis.set_xlabel("Forecast horizon (hours)")
    axis.set_ylabel("Masked MAE (ug/m3)")
    axis.set_title("Validation masked MAE by forecast horizon")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    output_path = figures_dir / f"validation_horizon_mae_seed_{seed}.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def plot_validation_time_series(
    target: np.ndarray,
    prediction: np.ndarray,
    valid: np.ndarray,
    timestamps: np.ndarray,
    station_ids: list[str],
    figures_dir: Path,
    seed: int,
) -> Path:
    target_values, prediction_values, mask = _validation_plot_arrays(
        target, prediction, valid
    )
    time_values = np.asarray(timestamps)
    if time_values.shape != target_values.shape[:2]:
        raise ValueError(
            "timestamps must match the validation sample and horizon dimensions"
        )
    if len(station_ids) != target_values.shape[2]:
        raise ValueError(
            "station_ids length must match the validation station dimension"
        )
    figures_dir.mkdir(parents=True, exist_ok=True)
    if np.issubdtype(time_values.dtype, np.datetime64):
        time_ns = time_values.astype("datetime64[ns]").astype(np.int64)
    else:
        time_ns = time_values.astype(np.int64)
    flat_times = time_ns.reshape(-1)

    figure, axes = plt.subplots(
        len(station_ids),
        1,
        figsize=(12, max(3, 2.8 * len(station_ids))),
        sharex=True,
        squeeze=False,
    )
    for station_index, station_id in enumerate(station_ids):
        station_mask = mask[:, :, station_index].reshape(-1)
        station_target = target_values[:, :, station_index].reshape(-1)[
            station_mask
        ]
        station_prediction = prediction_values[:, :, station_index].reshape(-1)[
            station_mask
        ]
        station_times = flat_times[station_mask]
        axis = axes[station_index, 0]
        if station_times.size:
            unique_times, inverse = np.unique(station_times, return_inverse=True)
            counts = np.bincount(inverse)
            observed = np.bincount(inverse, weights=station_target) / counts
            predicted = np.bincount(inverse, weights=station_prediction) / counts
            dates = unique_times.astype("datetime64[ns]")
            axis.plot(dates, observed, label="Observed")
            axis.plot(dates, predicted, label="Predicted")
            axis.legend(loc="best")
        else:
            axis.text(0.5, 0.5, "No valid Omega cells", ha="center", va="center")
        axis.set_ylabel(f"{station_id}\nug/m3")
        axis.grid(True, alpha=0.3)
    axes[-1, 0].set_xlabel("Validation target time (UTC)")
    figure.suptitle("Validation predicted vs observed time series")
    figure.tight_layout()
    output_path = figures_dir / f"validation_predicted_vs_observed_seed_{seed}.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path
