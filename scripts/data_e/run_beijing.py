from __future__ import annotations

import argparse
import csv
import io
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_e.dataset_beijing import WindowedBeijingDataset
from src.engine.metrics_extra import (
    apply_eval_masks,
    invert_target,
    masked_validation_metrics,
)
from src.engine.training import fit, observed_source_mask, seed_everything
from src.models.wind_gated_stgnn import WindGatedSTGNN


DATASETS = (
    "beijing_N05",
    "beijing_N10",
    "beijing_N17",
    "beijing_N34",
    "beijing_N05_burst",
    "beijing_N34_burst",
)
SMOKE_EPOCHS = 2
SMOKE_BATCH_LIMIT = 4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
HUBER_DELTA = 1.0
_REAL_STDOUT = sys.__stdout__


def _log(message: str) -> None:
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"[{stamp}] {message}", file=_REAL_STDOUT, flush=True)


class _LimitedLoader:
    def __init__(self, loader: DataLoader, limit: int | None) -> None:
        self.loader = loader
        self.limit = limit

    def __len__(self) -> int:
        batch_count = len(self.loader)
        return min(batch_count, self.limit) if self.limit is not None else batch_count

    def __iter__(self) -> Iterator[tuple[torch.Tensor, ...]]:
        batches = iter(self.loader)
        yield from islice(batches, self.limit) if self.limit is not None else batches


class _FitProgress(io.TextIOBase):
    _batch_pattern = re.compile(
        r"epoch \d+ (?:train|val) batch \d+/\d+ loss "
        r"[0-9.eE+-]+ elapsed \d+s eta \d+s"
    )
    _epoch_pattern = re.compile(
        r"epoch=(\d+)\s+train_\w+=([0-9.eE+-]+)\s+"
        r"val_\w+=([0-9.eE+-]+)\s+lr=([0-9.eE+-]+)"
    )
    _memory_pattern = re.compile(
        r"gpu_max_memory_allocated_gb=([0-9.eE+-]+)"
    )
    _early_pattern = re.compile(
        r"early_stop epoch=(\d+)\s+best_val_\w+=([0-9.eE+-]+)"
    )

    def __init__(self, total_epochs: int, device: torch.device) -> None:
        super().__init__()
        self.total_epochs = total_epochs
        self.device = device
        self.last_epoch_completed_at = time.perf_counter()
        self.history: list[dict[str, float | int]] = []
        self._buffer = ""
        self._processing = False

    def write(self, text: str) -> int:
        if self._processing:
            _REAL_STDOUT.write(text)
            _REAL_STDOUT.flush()
            return len(text)
        self._processing = True
        try:
            self._buffer += text
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                line = line.strip()
                if line:
                    self._process(line)
        finally:
            self._processing = False
        return len(text)

    def flush(self) -> None:
        if self._processing:
            _REAL_STDOUT.flush()
            return
        self._processing = True
        try:
            line = self._buffer.strip()
            self._buffer = ""
            if line:
                self._process(line)
            _REAL_STDOUT.flush()
        finally:
            self._processing = False

    def _process(self, line: str) -> None:
        if self._batch_pattern.search(line):
            _log(line)
            return
        epoch_match = self._epoch_pattern.search(line)
        if epoch_match:
            now = time.perf_counter()
            epoch_seconds = now - self.last_epoch_completed_at
            self.last_epoch_completed_at = now
            memory_match = self._memory_pattern.search(line)
            peak_memory = (
                float(memory_match.group(1))
                if memory_match is not None
                else 0.0
            )
            epoch = int(epoch_match.group(1))
            train_loss = float(epoch_match.group(2))
            val_loss = float(epoch_match.group(3))
            learning_rate = float(epoch_match.group(4))
            self.history.append(
                {
                    "epoch": epoch,
                    "epoch_seconds": epoch_seconds,
                    "peak_gpu_memory_gb": peak_memory,
                }
            )
            _log(
                f"epoch {epoch}/{self.total_epochs}: train_loss={train_loss:.6f} "
                f"val_loss={val_loss:.6f} lr={learning_rate:.3e} "
                f"epoch_seconds={epoch_seconds:.1f} "
                f"peak_gpu_memory_gb={peak_memory:.3f}"
            )
            return
        early_match = self._early_pattern.search(line)
        if early_match:
            _log(
                f"early stopping at epoch {early_match.group(1)} "
                f"(best validation loss {float(early_match.group(2)):.6f})"
            )
            return
        _REAL_STDOUT.write(f"{line}\n")
        _REAL_STDOUT.flush()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _git_hash() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _write_history(
    path: Path,
    history: list[dict[str, Any]],
    timing_rows: list[dict[str, float | int]],
) -> None:
    fields = ("epoch", "train_loss", "val_loss", "lr", "seconds")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, timing in zip(history, timing_rows):
            writer.writerow(
                {
                    "epoch": row["epoch"],
                    "train_loss": row["train_loss"],
                    "val_loss": row["val_loss"],
                    "lr": row["learning_rate"],
                    "seconds": timing["epoch_seconds"],
                }
            )


def _write_loss_plot(path: Path, history: list[dict[str, Any]]) -> None:
    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_loss"]) for row in history]
    val_loss = [float(row["val_loss"]) for row in history]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(epochs, train_loss, label="train")
    axis.plot(epochs, val_loss, label="validation")
    if val_loss:
        axis.axvline(epochs[int(np.argmin(val_loss))], color="gray", linestyle="--")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Observed-target masked Huber loss (z-space)")
    axis.set_title("Beijing validation training history")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _predict(
    model: WindGatedSTGNN,
    loader: DataLoader,
    device: torch.device,
    static_adjacency: torch.Tensor | None,
    *,
    mask_offline_sources: bool,
    mask_channel_index: int,
    mask_is_missing: bool,
) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.inference_mode():
        for x, adjacency, future_meteo, _, _ in loader:
            x = x.to(device, non_blocking=True)
            adjacency = adjacency.to(device, non_blocking=True)
            future_meteo = future_meteo.to(device, non_blocking=True)
            kwargs: dict[str, torch.Tensor] = {}
            if static_adjacency is not None:
                kwargs["static_adj"] = static_adjacency.to(device)
            if mask_offline_sources:
                kwargs["m_hist"] = observed_source_mask(
                    x,
                    mask_channel_index,
                    mask_is_missing,
                )
            prediction = model(x, adjacency, future_meteo, **kwargs)
            if not isinstance(prediction, torch.Tensor):
                raise TypeError("WindGatedSTGNN returned a non-tensor prediction")
            predictions.append(prediction.cpu().numpy())
    if not predictions:
        raise ValueError("validation loader produced no predictions")
    return np.concatenate(predictions, axis=0)


def _collect_validation_arrays(
    dataset: WindowedBeijingDataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    target_z = np.stack(
        [dataset.get_target_z(index) for index in range(len(dataset))],
        axis=0,
    )
    target_raw = np.stack(
        [dataset.get_raw_target(index) for index in range(len(dataset))],
        axis=0,
    )
    observed_mask = np.stack(
        [dataset.get_target_mask(index) for index in range(len(dataset))],
        axis=0,
    )
    dense_available = dataset.y_mask_dense is not None
    metric_mask = np.stack(
        [
            dataset.get_target_mask(index, dense=dense_available)
            for index in range(len(dataset))
        ],
        axis=0,
    )
    return target_z, target_raw, observed_mask, metric_mask, dense_available


def _validate_target_inverse(
    target_z: np.ndarray,
    target_raw: np.ndarray,
    observed_mask: np.ndarray,
    eval_node_mask: np.ndarray,
    mean: float,
    std: float,
    transform: str,
) -> float:
    inverse = np.asarray(invert_target(target_z, mean, std, transform), dtype=np.float64)
    observed = apply_eval_masks(observed_mask, eval_node_mask)
    observed &= np.isfinite(target_raw)
    if not np.any(observed):
        raise ValueError("validation inverse check has no observed target cells")
    max_difference = float(np.abs(inverse[observed] - target_raw[observed]).max())
    if not np.allclose(
        inverse[observed],
        target_raw[observed],
        rtol=1e-5,
        atol=1e-4,
    ):
        raise ValueError(
            "validation target inverse-transform check failed: "
            f"max abs difference {max_difference:.9g}"
        )
    return max_difference


def _metrics_for_mask(
    target_raw: np.ndarray,
    predictions_raw: np.ndarray,
    target_mask: np.ndarray,
    eval_node_mask: np.ndarray,
    step_hours: int,
) -> tuple[dict[str, Any], int]:
    valid = apply_eval_masks(target_mask, eval_node_mask)
    valid &= np.isfinite(target_raw)
    recomputed_cells = int(valid.sum())
    metrics = masked_validation_metrics(
        target_raw,
        predictions_raw,
        valid,
        step_hours=step_hours,
    )
    return metrics, recomputed_cells


def _run(args: argparse.Namespace) -> None:
    started_at = time.perf_counter()
    is_burst = args.dataset.endswith("_burst")
    if args.mask_offline_sources and not is_burst:
        raise ValueError(
            "--mask-offline-sources is only valid for the Beijing burst datasets"
        )

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "not used"
    results_root = PROJECT_ROOT / "results_data_e"
    output_parent = results_root / "_smoke" if args.smoke else results_root
    output_dir = (
        output_parent / args.dataset / args.graph_mode / "bundled" / f"seed_{args.seed}"
    )
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite run folder: {output_dir}")

    built_dir = PROJECT_ROOT / "data_e" / "built" / args.dataset
    metadata = _read_json(built_dir / "metadata.json")
    scaler = _read_json(built_dir / "scaler_stats.json")
    history_steps = int(metadata["T_in"])
    horizon_steps = int(metadata["T_out"])
    num_nodes = int(metadata["N"])
    in_channels = int(metadata["in_channels"])
    meteo_dim = int(metadata["meteo_dim"])
    step_hours = int(metadata["step_hours"])
    mask_channel_index = int(metadata["mask_channel_index"])
    mask_is_missing = bool(metadata["mask_is_missing"])
    metadata_transform = metadata.get("target_transform")
    scaler_transform = scaler.get("target_transform")
    if not isinstance(scaler_transform, str) or not scaler_transform:
        raise ValueError("scaler_stats.json must define a target_transform")
    target_transform = scaler_transform
    if history_steps != 24 or horizon_steps != 24 or step_hours != 1:
        raise ValueError(
            "Beijing runner requires metadata T_in=T_out=24 and step_hours=1; "
            f"got T_in={history_steps}, T_out={horizon_steps}, "
            f"step_hours={step_hours}"
        )
    if target_transform != "zscore" or (
        metadata_transform is not None and metadata_transform != target_transform
    ):
        raise ValueError(
            "Beijing target transform must be zscore and agree with metadata "
            f"when present; got metadata={metadata_transform!r}, "
            f"scaler_stats.json={target_transform!r}"
        )
    mean = float(scaler["mean"])
    std = float(scaler["std"])
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
        raise ValueError(f"Invalid target scaler mean/std: {mean}, {std}")

    epochs = SMOKE_EPOCHS if args.smoke else args.epochs
    patience = min(args.patience, epochs)
    _log(
        f"start dataset={args.dataset} graph_mode={args.graph_mode} "
        f"seed={args.seed} batch_size={args.batch_size} device={device} "
        f"gpu={gpu_name} mask_offline_sources={args.mask_offline_sources} "
        f"output={output_dir}"
    )

    seed_everything(args.seed)
    train_dataset = WindowedBeijingDataset(built_dir, "train")
    val_dataset = WindowedBeijingDataset(built_dir, "validation")
    if train_dataset.num_nodes != num_nodes or val_dataset.num_nodes != num_nodes:
        raise ValueError("Dataset node counts do not match metadata")

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    smoke_limit = SMOKE_BATCH_LIMIT if args.smoke else None
    train_fit_loader = _LimitedLoader(train_loader, smoke_limit)
    val_fit_loader = _LimitedLoader(val_loader, smoke_limit)
    _log(
        f"split=train windows={len(train_dataset)} "
        f"batches_per_epoch={len(train_fit_loader)}"
    )
    _log(
        f"split=validation windows={len(val_dataset)} "
        f"batches_per_epoch={len(val_fit_loader)}"
    )
    if len(train_fit_loader) == 0 or len(val_fit_loader) == 0:
        raise ValueError("Train and validation splits must each contain windows")

    static_adjacency: torch.Tensor | None = None
    if args.graph_mode == "static":
        static_array = np.load(
            built_dir / "static_adj.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        if static_array.shape != (num_nodes, num_nodes):
            raise ValueError(
                f"static_adj shape {static_array.shape} does not match N={num_nodes}"
            )
        static_adjacency = torch.from_numpy(
            np.array(static_array, dtype=np.float32, copy=True)
        )

    model = WindGatedSTGNN(
        in_channels=in_channels,
        num_nodes=num_nodes,
        out_steps=horizon_steps,
        meteo_dim=meteo_dim,
        use_weather_lstm=False,
        use_edge_weights=args.graph_mode == "static",
        graph_mode=args.graph_mode,
        mask_offline_sources=args.mask_offline_sources,
        use_future_meteo=True,
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    _log(f"model built parameters={parameter_count}")

    run_epochs = epochs
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite run folder: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    fit_progress = _FitProgress(run_epochs, device)
    previous_stdout = sys.stdout
    try:
        sys.stdout = fit_progress
        history = fit(
            model,
            train_fit_loader,  # type: ignore[arg-type]
            val_fit_loader,  # type: ignore[arg-type]
            device,
            epochs=run_epochs,
            patience=patience,
            learning_rate=LEARNING_RATE,
            checkpoint_path=output_dir / "best.pt",
            seed=args.seed,
            loss_name="huber",
            weight_decay=WEIGHT_DECAY,
            grad_clip=GRAD_CLIP,
            huber_delta=HUBER_DELTA,
            prediction_horizon=horizon_steps,
            mask_channel_index=mask_channel_index,
            mask_is_missing=mask_is_missing,
            static_adj=static_adjacency,
            progress_every=args.progress_every,
        )
    finally:
        sys.stdout = previous_stdout
        fit_progress.flush()
    if not history:
        raise RuntimeError("training.fit returned no epoch history")
    if len(fit_progress.history) != len(history):
        raise RuntimeError("Could not parse all epoch progress from training.fit")

    predictions_z = _predict(
        model,
        val_loader,
        device,
        static_adjacency,
        mask_offline_sources=args.mask_offline_sources,
        mask_channel_index=mask_channel_index,
        mask_is_missing=mask_is_missing,
    )
    target_z, target_raw, observed_mask, primary_mask, dense_available = (
        _collect_validation_arrays(val_dataset)
    )
    if predictions_z.shape != target_z.shape:
        raise ValueError(
            f"prediction shape {predictions_z.shape} != target shape {target_z.shape}"
        )
    inverse_check_diff = _validate_target_inverse(
        target_z,
        target_raw,
        observed_mask,
        np.asarray(val_dataset.eval_node_mask, dtype=bool),
        mean,
        std,
        target_transform,
    )
    _log(f"inverse check passed (max abs diff {inverse_check_diff:.9g})")
    predictions_raw = np.asarray(
        invert_target(predictions_z, mean, std, target_transform),
        dtype=np.float32,
    )

    _log("saving raw-unit validation_predictions.npy before computing metrics")
    np.save(output_dir / "validation_predictions.npy", predictions_raw)

    eval_node_mask = np.asarray(val_dataset.eval_node_mask, dtype=bool)
    primary_metrics, recomputed_primary_cells = _metrics_for_mask(
        target_raw,
        predictions_raw,
        primary_mask,
        eval_node_mask,
        step_hours,
    )
    observed_metrics, recomputed_observed_cells = _metrics_for_mask(
        target_raw,
        predictions_raw,
        observed_mask,
        eval_node_mask,
        step_hours,
    )
    primary_expected_key = (
        "expected_val_cells_dense" if dense_available else "expected_val_cells"
    )
    primary_metadata_cells = int(metadata[primary_expected_key])
    observed_metadata_cells = int(metadata["expected_val_cells"])
    primary_actual_cells = int(primary_metrics["valid_cells"])
    observed_actual_cells = int(observed_metrics["valid_cells"])
    _log(
        f"primary valid_cells actual={primary_actual_cells} "
        f"recomputed={recomputed_primary_cells} metadata="
        f"{primary_metadata_cells} mask="
        f"{'Y_mask_dense' if dense_available else 'Y_mask'}"
    )
    _log(
        f"observed valid_cells actual={observed_actual_cells} "
        f"recomputed={recomputed_observed_cells} "
        f"metadata={observed_metadata_cells} mask=Y_mask"
    )
    if primary_actual_cells != recomputed_primary_cells:
        raise ValueError(
            f"primary valid_cells={primary_actual_cells}, "
            f"recomputed from mask={recomputed_primary_cells}"
        )
    if observed_actual_cells != recomputed_observed_cells:
        raise ValueError(
            f"observed valid_cells={observed_actual_cells}, "
            f"recomputed from mask={recomputed_observed_cells}"
        )
    if primary_metadata_cells != recomputed_primary_cells:
        raise ValueError(
            f"primary mask count={recomputed_primary_cells}, "
            f"metadata {primary_expected_key}={primary_metadata_cells}"
        )
    if observed_metadata_cells != recomputed_observed_cells:
        raise ValueError(
            f"observed mask count={recomputed_observed_cells}, "
            f"metadata expected_val_cells={observed_metadata_cells}"
        )

    config = {
        "dataset": args.dataset,
        "graph_mode": args.graph_mode,
        "meteo_mode": "bundled",
        "seed": args.seed,
        "device": str(device),
        "batch_size": args.batch_size,
        "epochs_requested": run_epochs,
        "patience": patience,
        "num_nodes": num_nodes,
        "input_channels": in_channels,
        "channel_order": metadata["channel_order"],
        "history_steps": history_steps,
        "horizon_steps": horizon_steps,
        "step_hours": step_hours,
        "meteo_dim": meteo_dim,
        "meteo_channel_order": metadata["meteo_channel_order"],
        "target_transform": target_transform,
        "target_mean": mean,
        "target_std": std,
        "mask_channel_index": mask_channel_index,
        "mask_is_missing": mask_is_missing,
        "mask_offline_sources": args.mask_offline_sources,
        "training_target_array": "Y_target_z.npy (dense PM2.5 in z-space)",
        "training_mask": (
            "Y_mask.npy (observed targets) AND eval_node_mask.npy "
            "(target stations only)"
        ),
        "primary_metric_target_array": "PM25_raw.npy (dense raw PM2.5)",
        "primary_metric_mask": (
            "Y_mask_dense.npy AND eval_node_mask.npy"
            if dense_available
            else "Y_mask.npy AND eval_node_mask.npy (dense mask unavailable)"
        ),
        "observed_metric_target_array": "PM25_raw.npy",
        "observed_metric_mask": "Y_mask.npy AND eval_node_mask.npy",
        "primary_metric_file": "metrics.json",
        "observed_metric_file": "metrics_observed.json",
        "expected_val_cells": observed_metadata_cells,
        "expected_val_cells_dense": (
            primary_metadata_cells if dense_available else None
        ),
        "smoke": bool(args.smoke),
        "parameter_count": parameter_count,
        "model_config": {
            "in_channels": in_channels,
            "num_nodes": num_nodes,
            "out_steps": horizon_steps,
            "meteo_dim": meteo_dim,
            "use_weather_lstm": False,
            "use_edge_weights": args.graph_mode == "static",
            "graph_mode": args.graph_mode,
            "mask_offline_sources": args.mask_offline_sources,
            "use_future_meteo": True,
        },
        "training": {
            "loss": "huber",
            "huber_delta": HUBER_DELTA,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "smoke_batch_limit": SMOKE_BATCH_LIMIT if args.smoke else None,
        },
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(primary_metrics, indent=2, sort_keys=True, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "metrics_observed.json").write_text(
        json.dumps(observed_metrics, indent=2, sort_keys=True, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    _write_history(output_dir / "history.csv", history, fit_progress.history)
    _write_loss_plot(output_dir / "loss_curves.png", history)

    wall_seconds = time.perf_counter() - started_at
    run_log = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_hash": _git_hash(),
        "seed": args.seed,
        "hyperparameters": config,
        "metrics": primary_metrics,
        "metrics_observed": observed_metrics,
        "epoch_timing": fit_progress.history,
        "wall_clock_seconds": wall_seconds,
    }
    (output_dir / "run_log.json").write_text(
        json.dumps(run_log, indent=2, sort_keys=True, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    _log(
        f"summary MAE={float(primary_metrics['masked_mae']):.4f} "
        f"RMSE={float(primary_metrics['masked_rmse']):.4f} "
        f"R2={float(primary_metrics['overall_r2']):.4f} "
        f"valid_cells={primary_actual_cells}"
    )
    _log(f"total wall-clock time={wall_seconds:.1f}s output={output_dir}")


def main() -> None:
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(
        description="Train WindGatedSTGNN on the isolated Beijing dataset."
    )
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument(
        "--graph-mode",
        choices=("none", "static", "dynamic"),
        default="dynamic",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--device", default=default_device)
    parser.add_argument("--mask-offline-sources", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.patience < 1:
        parser.error("--patience must be positive")
    if not 1 <= args.progress_every <= 100:
        parser.error("--progress-every must be between 1 and 100")
    _run(args)


if __name__ == "__main__":
    main()
