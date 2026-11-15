from __future__ import annotations

import csv
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
    VARIANT_CHANNELS,
    VARIANT_DATA_DIRS,
)
from src.engine.continuous_dataset import (
    ContinuousWindowDataset,
    ModelInputView,
    _station_coordinates,
    compare_d_f_graphs,
)
from src.engine.metrics_extra import (
    metric_values,
    spatial_r2_rows,
    spatial_r2_summary,
)
from src.engine.target_transforms import inverse_transform, load_target_transform
from src.engine.training import fit, seed_everything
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


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_state() -> tuple[str, bool]:
    commit_hash = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return commit_hash, bool(status.strip())


def _station_ids(data_dir: Path) -> list[str]:
    with (data_dir / "stations_selected.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        rows = sorted(csv.DictReader(file), key=lambda row: int(row["node_id"]))
    if len(rows) != 5:
        raise ValueError(f"expected 5 stations, found {len(rows)}")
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
                            "none",
                            "oracle future weather (ERA5 actuals)",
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
    if variant not in {"D", "F"}:
        raise ValueError(f"Phase 3 runner only supports D/F, got {variant!r}")
    if args.mode not in {"smoke", "main"}:
        raise ValueError("Phase 3 supports only --mode smoke or --mode main")
    if args.seed not in {42, 43, 44}:
        raise ValueError("Phase 3 seeds are fixed to 42, 43, and 44")
    if args.ablation != "none" or getattr(args, "use_weather_lstm", False):
        raise ValueError("Phase 3 supports the fixed oracle-weather model only")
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

    start_utc = _utc_now()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; no CPU fallback will be used.")
    data_dir = args.data_dir or VARIANT_DATA_DIRS[variant]
    transform_variant, mean, std = load_target_transform(data_dir)
    if transform_variant != variant:
        raise ValueError(
            f"requested {variant}, but {data_dir} identifies as {transform_variant}"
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
    else:
        graph_audit = None

    channel_count = VARIANT_CHANNELS[variant]
    train_dataset = ContinuousWindowDataset(
        data_dir, variant, "train", channel_count=channel_count
    )
    validation_dataset = ContinuousWindowDataset(
        data_dir, variant, "validation", channel_count=channel_count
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
    seed_dir = PROJECT_ROOT / "results" / "phase3" / variant / f"seed_{args.seed}"
    output_dir = (
        seed_dir / f"smoke_{args.device}"
        if args.mode == "smoke"
        else seed_dir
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
        "use_weather_lstm": False,
        "weather_loss_weight": 1.0,
    }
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
        "future_weather": "oracle ERA5",
        "loss": "masked Huber",
    }
    config = {
        "variant": variant,
        "data_dir": str(data_dir),
        "seed": args.seed,
        "channel_count": channel_count,
        "station_count": 5,
        "architecture": model_config,
        "hyperparameters": hyperparameters,
        "target_transform": {
            "formula": "expm1(z * std + mean)",
            "mean": mean,
            "std": std,
            "inverse_clipping": False,
        },
        "window_counts": split_counts,
        "graph_equivalence": graph_audit,
        "git_commit": commit_hash,
        "dirty_worktree": dirty_worktree,
        "output_dir": str(output_dir),
    }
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
    model = WindGatedSTGNN(**model_config)
    print(
        f"run={args.mode} variant={variant} device={device} seed={args.seed} "
        f"hyperparameters={json.dumps(hyperparameters, sort_keys=True)}"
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
    )
    training_seconds = time.perf_counter() - training_started
    checkpoint = torch.load(output_dir / "best.pt", map_location="cpu")
    selected_model = WindGatedSTGNN(**checkpoint["model_config"])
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
            prediction_z = selected_model(
                batch["X_history"].to(device),
                batch["Wind_Graphs"].to(device),
                batch["Future_Meteo"].to(device),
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
    prediction_raw = inverse_transform(
        np.concatenate(prediction_parts), variant, mean, std
    )
    target_raw = np.concatenate(target_parts)
    valid = np.concatenate(valid_parts) & np.isfinite(target_raw)
    yesterday_prediction = np.concatenate(yesterday_parts)
    yesterday_valid = np.concatenate(yesterday_valid_parts) & valid
    last_observed_prediction = np.concatenate(last_observed_parts)
    last_observed_valid = np.concatenate(last_observed_valid_parts) & valid
    timestamps = np.concatenate(timestamp_parts)
    station_ids = _station_ids(Path(data_dir))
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
    run_log = {
        "start_utc": start_utc,
        "end_utc": _utc_now(),
        "git_commit": commit_hash,
        "dirty_worktree": dirty_worktree,
        "mode": args.mode,
        "device": str(device),
        "seed": args.seed,
        "variant": variant,
        "hyperparameters": hyperparameters,
        "architecture": model_config,
        "channel_count": channel_count,
        "station_count": 5,
        "window_counts": split_counts,
        "best_epoch": int(checkpoint["epoch"]),
        "training_seconds": training_seconds,
        "validation_metrics": validation_metrics,
        "graph_equivalence": graph_audit,
    }
    (output_dir / "run_log.json").write_text(
        json.dumps(run_log, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
