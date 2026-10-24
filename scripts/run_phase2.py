import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, TextIO

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DROPOUT, F, GAT_HEADS, GAT_HIDDEN, GAT_OUT, GRU_HIDDEN
from config import LSTM_HIDDEN, SEED, T_OUT, VARIANT_DATA_DIRS, WEATHER_LOSS_WEIGHT
from src.engine.handoff_dataset import HandoffDataset
from src.engine.target_transforms import inverse_transform, load_target_transform
from src.engine.training import fit, seed_everything
from src.models.wind_gated_stgnn import WindGatedSTGNN


DEFAULT_EPOCHS = 60
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
PATIENCE = 10
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
HUBER_DELTA = 1.0
ABLATIONS = {
    "no_graph": {"use_graph": False},
    "no_temporal_attention": {"use_attention": False},
    "no_future_weather": {"use_future_meteo": False},
    "mse_loss": {},
}


class Tee:
    def __init__(self, console: TextIO, log_file: TextIO) -> None:
        self.console = console
        self.log_file = log_file

    def write(self, value: str) -> int:
        self.console.write(value)
        self.log_file.write(value)
        return len(value)

    def flush(self) -> None:
        self.console.flush()
        self.log_file.flush()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def git_commit_hash() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def run_label(use_weather_lstm: bool) -> str:
    return (
        "predicted future weather (weather LSTM)"
        if use_weather_lstm
        else "oracle future weather (ERA5 actuals)"
    )


def model_config(use_weather_lstm: bool, ablation: str = "none") -> dict[str, Any]:
    config = {
        "in_features": F,
        "gat_hidden": GAT_HIDDEN,
        "gat_out": GAT_OUT,
        "gat_heads": GAT_HEADS,
        "lstm_hidden": LSTM_HIDDEN,
        "gru_hidden": GRU_HIDDEN,
        "prediction_horizon": T_OUT,
        "dropout": DROPOUT,
        "use_graph": True,
        "use_attention": True,
        "use_future_meteo": True,
        "use_weather_lstm": use_weather_lstm,
        "weather_loss_weight": WEATHER_LOSS_WEIGHT,
    }
    if ablation not in {"none", "mse_loss"}:
        config.update(ABLATIONS[ablation])
    return config


def metric_values(
    prediction: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> tuple[float, float, int]:
    valid = (mask > 0) & np.isfinite(target)
    if np.any(valid & ~np.isfinite(prediction)):
        raise ValueError("non-finite prediction found for a masked-valid target")
    count = int(valid.sum())
    if count == 0:
        return float("nan"), float("nan"), 0
    error = prediction[valid] - target[valid]
    return float(np.abs(error).mean()), float(np.sqrt(np.square(error).mean())), count


def metric_rows(
    split: str,
    variant: str,
    label: str,
    prediction: np.ndarray,
    baseline: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    yesterday_observed: np.ndarray,
    station_ids: list[str],
    ablation: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    valid = (mask > 0) & np.isfinite(target)
    scopes: list[tuple[str, int | None, int | None]] = [("overall", None, None)]
    scopes.extend(("station", station_index, None) for station_index in range(len(station_ids)))
    scopes.extend(("horizon", None, step) for step in range(prediction.shape[1]))

    for source, values in (("model", prediction), ("same_hour_yesterday", baseline)):
        for subset in ("all_valid", "yesterday_observed"):
            subset_mask = valid.copy()
            if subset == "yesterday_observed":
                subset_mask &= yesterday_observed
            for scope, station_index, step in scopes:
                if scope == "station":
                    assert station_index is not None
                    selected_prediction = values[:, :, station_index]
                    selected_target = target[:, :, station_index]
                    selected_mask = subset_mask[:, :, station_index]
                    station_id = station_ids[station_index]
                    horizon_step = ""
                elif scope == "horizon":
                    assert step is not None
                    selected_prediction = values[:, step, :]
                    selected_target = target[:, step, :]
                    selected_mask = subset_mask[:, step, :]
                    station_id = ""
                    horizon_step = step + 1
                else:
                    selected_prediction = values
                    selected_target = target
                    selected_mask = subset_mask
                    station_id = ""
                    horizon_step = ""
                mae, rmse, count = metric_values(
                    selected_prediction, selected_target, selected_mask
                )
                rows.append(
                    {
                        "variant": variant,
                        "ablation": ablation,
                        "weather_mode": label,
                        "split": split,
                        "source": source,
                        "subset": subset,
                        "scope": scope,
                        "station_id": station_id,
                        "horizon_step": horizon_step,
                        "mae_ug_m3": mae,
                        "rmse_ug_m3": rmse,
                        "count": count,
                    }
                )
    return rows


def evaluate_split(
    data_dir: Path,
    split: str,
    variant: str,
    mean: float,
    std: float,
    model: WindGatedSTGNN,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dataset = HandoffDataset(data_dir, split)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    history_pm25: list[np.ndarray] = []
    yesterday_observed: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for x, adjacency, future_meteo, target, mask in loader:
            x_device = x.to(device, non_blocking=True)
            adjacency_device = adjacency.to(device, non_blocking=True)
            future_device = future_meteo.to(device, non_blocking=True)
            prediction = model(
                x_device,
                adjacency_device,
                None if model.use_weather_lstm else future_device,
            )
            predictions.append(prediction.cpu().numpy())
            targets.append(target.numpy())
            masks.append(mask.numpy())
            history_pm25.append(x[..., 0].numpy())
            yesterday_observed.append(x[..., 6].numpy() == 0)

    prediction_raw = inverse_transform(
        np.concatenate(predictions), variant, mean, std
    )
    target_raw = inverse_transform(np.concatenate(targets), variant, mean, std)
    raw_target_reference = np.load(
        data_dir / split / "Y_target_raw.npy", mmap_mode="r"
    )
    valid_targets = np.concatenate(masks) > 0
    if not np.allclose(
        target_raw[valid_targets],
        raw_target_reference[valid_targets],
        rtol=1e-5,
        atol=1e-4,
    ):
        raise ValueError(
            f"{variant} inverse-transformed {split} targets do not match raw targets"
        )
    history_raw = inverse_transform(
        np.concatenate(history_pm25), variant, mean, std
    )
    return (
        prediction_raw,
        target_raw,
        np.concatenate(masks),
        history_raw,
        np.concatenate(yesterday_observed),
    )


def load_station_ids(data_dir: Path) -> list[str]:
    with (data_dir / "stations_selected.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        stations = sorted(
            csv.DictReader(file), key=lambda row: int(row["node_id"])
        )
    if len(stations) != 5:
        raise ValueError(f"expected 5 station records, found {len(stations)}")
    return [row["station_id"] for row in stations]


def forecast_timestamps(timestamp_starts: np.ndarray, horizon: int) -> np.ndarray:
    timestamps_ns = (
        timestamp_starts[:, None]
        + np.arange(horizon, dtype=np.int64)[None, :] * 3_600_000_000_000
    )
    iso_strings = np.datetime_as_string(
        timestamps_ns.astype("datetime64[ns]"), unit="s"
    )
    return np.char.add(iso_strings, "Z")


def write_predictions(
    path: Path,
    split: str,
    data_dir: Path,
    variant: str,
    label: str,
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    baseline: np.ndarray,
    yesterday_observed: np.ndarray,
    ablation: str,
) -> None:
    station_ids = load_station_ids(data_dir)
    if len(station_ids) != prediction.shape[2]:
        raise ValueError("station metadata does not match the prediction node count")
    timestamp_starts = np.load(
        data_dir / split / "timestamps_target_start.npy", mmap_mode="r"
    )
    timestamps = forecast_timestamps(
        timestamp_starts, prediction.shape[1]
    )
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
            ]
        )
        for sample_index in range(prediction.shape[0]):
            for step in range(prediction.shape[1]):
                for station_index, station_id in enumerate(station_ids):
                    actual = target[sample_index, step, station_index]
                    writer.writerow(
                        [
                            variant,
                            ablation,
                            label,
                            split,
                            timestamps[sample_index, step],
                            station_id,
                            step + 1,
                            float(prediction[sample_index, step, station_index]),
                            "" if not np.isfinite(actual) else float(actual),
                            int(mask[sample_index, step, station_index] > 0),
                            float(baseline[sample_index, step, station_index]),
                            int(yesterday_observed[sample_index, step, station_index]),
                        ]
                    )


def write_curves(
    output_dir: Path, history: list[dict[str, Any]], title: str
) -> None:
    write_csv(output_dir / "loss_curves.csv", history)
    epochs = [int(row["epoch"]) for row in history]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(epochs, [float(row["train_loss"]) for row in history], label="train")
    axis.plot(epochs, [float(row["val_loss"]) for row in history], label="validation")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Masked loss (standardized target space)")
    axis.set_title(title)
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "loss_curves.png", dpi=160)
    plt.close(figure)


def write_run_config(output_dir: Path, config: dict[str, Any]) -> None:
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def training_command(args: argparse.Namespace) -> str:
    command = [
        sys.executable,
        "scripts/run_phase2.py",
        "--mode",
        args.mode,
        "--variant",
        args.variant,
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.learning_rate),
        "--patience",
        str(args.patience),
    ]
    if args.mode == "ablation":
        command.extend(["--ablation", args.ablation])
    if args.data_dir is not None:
        command.extend(["--data-dir", str(args.data_dir)])
    return subprocess.list2cmdline(command)


def lookup(
    rows: list[dict[str, Any]],
    split: str,
    source: str,
    subset: str,
    scope: str = "overall",
    horizon_step: int | None = None,
) -> dict[str, Any]:
    for row in rows:
        if (
            row["split"] == split
            and row["source"] == source
            and row["subset"] == subset
            and row["scope"] == scope
            and (horizon_step is None or int(row["horizon_step"]) == horizon_step)
        ):
            return row
    raise ValueError(
        f"Missing metric: {split}/{source}/{subset}/{scope}/{horizon_step}"
    )


def summary_row(config_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    metrics_path = config_path.parent / "metrics.csv"
    with metrics_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    summary: dict[str, Any] = {
        "variant": config["variant"],
        "run_type": config["run_type"],
        "ablation": config.get("ablation", "none"),
        "weather_mode": config["weather_mode"],
        "seed": config["seed"],
        "best_epoch": config["best_epoch"],
        "training_seconds": config["training_seconds"],
        "peak_gpu_memory_gb": config["peak_gpu_memory_gb"],
    }
    for split in ("validation", "test"):
        model_all = lookup(rows, split, "model", "all_valid")
        baseline_all = lookup(rows, split, "same_hour_yesterday", "all_valid")
        model_observed = lookup(rows, split, "model", "yesterday_observed")
        baseline_observed = lookup(rows, split, "same_hour_yesterday", "yesterday_observed")
        for prefix, item in (
            ("model", model_all),
            ("baseline_all_valid", baseline_all),
            ("model_yesterday_observed", model_observed),
            ("baseline_yesterday_observed", baseline_observed),
        ):
            summary[f"{split}_{prefix}_mae"] = item["mae_ug_m3"]
            summary[f"{split}_{prefix}_rmse"] = item["rmse_ug_m3"]
    return summary, rows


def comparison_text(
    rows: list[dict[str, Any]], split: str, subset: str
) -> str:
    model = lookup(rows, split, "model", subset)
    baseline = lookup(rows, split, "same_hour_yesterday", subset)
    overall_mae = float(model["mae_ug_m3"]) < float(baseline["mae_ug_m3"])
    overall_rmse = float(model["rmse_ug_m3"]) < float(baseline["rmse_ug_m3"])
    mae_wins: list[int] = []
    rmse_wins: list[int] = []
    for step in range(1, 25):
        model_step = lookup(rows, split, "model", subset, "horizon", step)
        baseline_step = lookup(
            rows, split, "same_hour_yesterday", subset, "horizon", step
        )
        if float(model_step["mae_ug_m3"]) < float(baseline_step["mae_ug_m3"]):
            mae_wins.append(step)
        if float(model_step["rmse_ug_m3"]) < float(baseline_step["rmse_ug_m3"]):
            rmse_wins.append(step)
    mae_steps = ", ".join(map(str, mae_wins)) if mae_wins else "none"
    rmse_steps = ", ".join(map(str, rmse_wins)) if rmse_wins else "none"
    overall = (
        "beats baseline by both MAE and RMSE"
        if overall_mae and overall_rmse
        else "does not beat baseline by both MAE and RMSE"
    )
    return (
        f"- {split}, `{subset}`: overall {overall}; "
        f"MAE horizon wins {len(mae_wins)}/24 (steps: {mae_steps}); "
        f"RMSE horizon wins {len(rmse_wins)}/24 (steps: {rmse_steps})."
    )


def write_summary() -> None:
    phase_dir = PROJECT_ROOT / "results" / "phase2"
    main_config_paths = [
        phase_dir / folder / "config.json"
        for folder in (
            "data_A_baseline",
            "data_B_log_transform",
            "data_C_clipped_log_transform",
        )
        if (phase_dir / folder / "config.json").is_file()
    ]
    ablation_config_paths = sorted(
        phase_dir.glob("data_*/ablations/*/config.json")
    )
    config_paths = main_config_paths + ablation_config_paths
    if not main_config_paths:
        return
    entries = [summary_row(path) for path in config_paths]
    write_csv(phase_dir / "summary.csv", [entry[0] for entry in entries])
    main_entries = [
        entry for entry in entries if entry[0]["run_type"] == "main"
    ]
    if len(main_entries) != 3:
        return

    best = min(main_entries, key=lambda entry: float(entry[0]["validation_model_mae"]))
    lines = [
        "# Phase 2 main runs",
        "",
        "Weather mode: oracle future weather (ERA5 actuals).",
        "Validation loss selected the checkpoint; test metrics were computed only after selection.",
        "",
        f"Best validation MAE in raw units: {best[0]['variant']} "
        f"({float(best[0]['validation_model_mae']):.4f} µg/m³).",
        "",
        "| Variant | Ablation | Weather mode | Validation MAE | Validation RMSE | Test MAE | Test RMSE | Best epoch | Train seconds | Peak GPU GB |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for summary, _ in entries:
        lines.append(
            f"| {summary['variant']} | {summary['ablation']} | {summary['weather_mode']} | "
            f"{float(summary['validation_model_mae']):.4f} | "
            f"{float(summary['validation_model_rmse']):.4f} | "
            f"{float(summary['test_model_mae']):.4f} | "
            f"{float(summary['test_model_rmse']):.4f} | "
            f"{summary['best_epoch']} | {float(summary['training_seconds']):.1f} | "
            f"{float(summary['peak_gpu_memory_gb']):.3f} |"
        )
    lines.extend(["", "## Same-hour-yesterday comparisons"])
    for summary, rows in entries:
        lines.extend(
            ["", f"### Variant {summary['variant']} / {summary['ablation']}"]
        )
        for split in ("validation", "test"):
            for subset in ("all_valid", "yesterday_observed"):
                lines.append(comparison_text(rows, split, subset))
    lines.extend(
        [
            "",
            "## Caveats",
            "",
            "- The test set covers only the monsoon period; test results were not used for selection.",
            "- These main runs use oracle future weather (ERA5 actuals), an optimistic information setting.",
            "- Log-space transforms and C's input clipping affect the learned scale and the available yesterday baseline values.",
            "- The network covers only five stations.",
            "- These are single-seed results; multi-seed runs are deferred.",
            "",
        ]
    )
    (phase_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; no CPU fallback will be used.")
    variant_data_dir = args.data_dir or VARIANT_DATA_DIRS[args.variant]
    variant, mean, std = load_target_transform(variant_data_dir)
    if variant != args.variant:
        raise ValueError(
            f"Requested variant {args.variant}, but {variant_data_dir} identifies as {variant}"
        )

    base_dir = PROJECT_ROOT / "results" / "phase2" / VARIANT_DATA_DIRS[args.variant].name
    if args.mode == "smoke":
        output_dir = base_dir / "smoke" / args.device
    elif args.mode == "ablation":
        output_dir = base_dir / "ablations" / args.ablation
    else:
        output_dir = base_dir
    if (output_dir / "config.json").exists():
        raise FileExistsError(
            f"Refusing to overwrite existing Phase 2 run: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    use_weather_lstm = getattr(args, "use_weather_lstm", False)
    if use_weather_lstm:
        raise ValueError("Weather-LSTM runs are deferred until the second pass is approved.")
    label = run_label(use_weather_lstm)
    device = torch.device(args.device)
    commit_hash = git_commit_hash()
    seed_everything(args.seed)
    selected_model_config = model_config(use_weather_lstm, args.ablation)
    loss_name = "mse" if args.ablation == "mse_loss" else "huber"
    config: dict[str, Any] = {
        "variant": args.variant,
        "data_dir": str(variant_data_dir),
        "run_type": args.mode,
        "ablation": args.ablation,
        "loss_name": loss_name,
        "weather_mode": label,
        "seed": args.seed,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "numpy_seed": args.seed,
        "torch_seed": args.seed,
        "cuda_seed": args.seed,
        "dataloader_seed": args.seed,
        "training_shuffle": args.mode != "smoke",
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "architecture": selected_model_config,
        "hyperparameters": {
            "epochs_requested": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "patience": args.patience,
            "huber_delta": HUBER_DELTA,
            "weather_loss_weight": WEATHER_LOSS_WEIGHT,
        },
        "target_transform": {
            "variant": variant,
            "mean": mean,
            "std": std,
        },
        "checkpoint_selection": "minimum validation loss only; test metrics are not used for selection",
        "git_commit": commit_hash,
        "command": training_command(args),
        "output_dir": str(output_dir),
    }
    metadata = json.loads((variant_data_dir / "metadata.json").read_text(encoding="utf-8"))
    (output_dir / "transform_stats.json").write_text(
        json.dumps(
            {
                "variant": variant,
                "pm25": metadata["pm25"],
                "weather_mode": label,
                "source_metadata": str(variant_data_dir / "metadata.json"),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_dir / "git_commit.txt").write_text(
        commit_hash + "\n", encoding="utf-8"
    )
    write_run_config(output_dir, config)

    log_path = output_dir / "run.log"
    with log_path.open("w", encoding="utf-8") as log_file:
        original_stdout = sys.stdout
        sys.stdout = Tee(original_stdout, log_file)
        try:
            print(f"run={args.mode} variant={args.variant} weather_mode={label}")
            print(f"device={device} device_name={config['device_name']}")
            print(
                f"seed={args.seed} torch={torch.__version__} "
                f"cuda={torch.version.cuda} cudnn_deterministic={torch.backends.cudnn.deterministic} "
                f"cudnn_benchmark={torch.backends.cudnn.benchmark}"
            )
            print(f"command={config['command']}")
            print(f"hyperparameters={json.dumps(config['hyperparameters'], sort_keys=True)}")
            train_dataset = HandoffDataset(variant_data_dir, "train")
            validation_dataset = HandoffDataset(variant_data_dir, "validation")
            train_generator = torch.Generator()
            train_generator.manual_seed(args.seed)
            train_loader = DataLoader(
                train_dataset,
                batch_size=args.batch_size,
                shuffle=args.mode != "smoke",
                generator=train_generator if args.mode != "smoke" else None,
                num_workers=0,
                pin_memory=device.type == "cuda",
            )
            validation_loader = DataLoader(
                validation_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=device.type == "cuda",
            )
            model = WindGatedSTGNN(**selected_model_config)
            best_checkpoint = output_dir / "best.pt"
            last_checkpoint = output_dir / "last.pt"
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start_time = time.perf_counter()
            history = fit(
                model,
                train_loader,
                validation_loader,
                device,
                epochs=args.epochs,
                patience=args.patience,
                learning_rate=args.learning_rate,
                checkpoint_path=best_checkpoint,
                seed=args.seed,
                loss_name=loss_name,
                weather_loss_weight=WEATHER_LOSS_WEIGHT,
                last_checkpoint_path=last_checkpoint,
                weight_decay=WEIGHT_DECAY,
                grad_clip=GRAD_CLIP,
                huber_delta=HUBER_DELTA,
            )
            training_seconds = time.perf_counter() - start_time
            write_curves(
                output_dir, history, f"{variant} / {args.ablation} / {label}"
            )
            best_checkpoint_data = torch.load(best_checkpoint, map_location="cpu")
            selected_model = WindGatedSTGNN(**best_checkpoint_data["model_config"])
            selected_model.load_state_dict(best_checkpoint_data["model_state_dict"])
            selected_model.to(device)
            selected_model.eval()
            splits = ("validation",) if args.mode == "smoke" else ("validation", "test")
            all_metrics: list[dict[str, Any]] = []
            station_ids = load_station_ids(variant_data_dir)
            for split in splits:
                prediction, target, mask, yesterday, yesterday_observed = evaluate_split(
                    variant_data_dir,
                    split,
                    variant,
                    mean,
                    std,
                    selected_model,
                    args.batch_size,
                    device,
                )
                split_metrics = metric_rows(
                    split,
                    variant,
                    label,
                    prediction,
                    yesterday,
                    target,
                    mask,
                    yesterday_observed,
                    station_ids,
                    args.ablation,
                )
                all_metrics.extend(split_metrics)
                write_predictions(
                    output_dir / f"{split}_predictions.csv",
                    split,
                    variant_data_dir,
                    variant,
                    label,
                    prediction,
                    target,
                    mask,
                    yesterday,
                    yesterday_observed,
                    args.ablation,
                )
                overall = lookup(
                    split_metrics, split, "model", "all_valid"
                )
                print(
                    f"{split}: model MAE={float(overall['mae_ug_m3']):.4f} "
                    f"RMSE={float(overall['rmse_ug_m3']):.4f} "
                    f"valid={overall['count']}"
                )
            write_csv(output_dir / "metrics.csv", all_metrics)
            peak_memory_gb = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            config.update(
                {
                    "best_epoch": int(best_checkpoint_data["epoch"]),
                    "best_validation_loss": float(best_checkpoint_data["val_loss"]),
                    "training_seconds": training_seconds,
                    "peak_gpu_memory_gb": peak_memory_gb,
                    "completed_epochs": len(history),
                }
            )
            write_run_config(output_dir, config)
            print(
                f"best_epoch={config['best_epoch']} "
                f"best_validation_loss={config['best_validation_loss']:.8f}"
            )
            print(
                f"training_seconds={training_seconds:.1f} "
                f"peak_gpu_memory_gb={peak_memory_gb:.3f}"
            )
        except torch.cuda.OutOfMemoryError:
            print(
                "CUDA out of memory. Stopping this run without changing batch size "
                "or falling back to CPU."
            )
            raise
        finally:
            sys.stdout = original_stdout
    if args.mode in {"main", "ablation"}:
        write_summary()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one CUDA-compatible Phase 2 forecast experiment."
    )
    parser.add_argument("--mode", choices=("smoke", "main", "ablation"), default="main")
    parser.add_argument("--variant", choices=("A", "B", "C"), required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--ablation", choices=("none", *ABLATIONS), default="none")
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 1 if args.mode == "smoke" else DEFAULT_EPOCHS
    if args.mode == "smoke" and args.variant != "A":
        parser.error("The required GPU smoke test must use variant A.")
    if args.mode == "ablation" and args.ablation == "none":
        parser.error("An ablation mode requires --ablation.")
    if args.mode != "ablation" and args.ablation != "none":
        parser.error("--ablation can only be used with --mode ablation.")
    if args.batch_size != BATCH_SIZE:
        parser.error(f"Phase 2 batch size is fixed at {BATCH_SIZE}.")
    if args.learning_rate != LEARNING_RATE:
        parser.error(f"Phase 2 learning rate is fixed at {LEARNING_RATE}.")
    run(args)


if __name__ == "__main__":
    main()
