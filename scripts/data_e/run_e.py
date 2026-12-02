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

from src.data_e.dataset_e import (
    HORIZON_STEPS,
    HISTORY_STEPS,
    WindowedEDataset,
)
from src.engine.metrics_extra import apply_eval_masks, masked_validation_metrics
from src.engine.training import fit, seed_everything
from src.models.wind_gated_stgnn import WindGatedSTGNN


DEFAULT_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10
SMOKE_EPOCHS = 2
SMOKE_BATCH_LIMIT = 4
HUBER_DELTA = 1.0
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
_REAL_STDOUT = sys.__stdout__


def _clock() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _log(message: str) -> None:
    _REAL_STDOUT.write(f"{_clock()} {message}\n")
    _REAL_STDOUT.flush()


class _GraphModeView(Dataset[tuple[torch.Tensor, ...]]):
    def __init__(self, dataset: WindowedEDataset, graph_mode: str) -> None:
        self.dataset = dataset
        self.graph_mode = graph_mode
        self.num_nodes = dataset.num_nodes

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        x, adjacency, future_meteo, target, mask = self.dataset[index]
        if self.graph_mode == "none":
            identity = torch.eye(self.num_nodes, dtype=torch.float32)
            adjacency = identity.unsqueeze(0).expand(
                HISTORY_STEPS, self.num_nodes, self.num_nodes
            ).clone()
        return x, adjacency, future_meteo, target, mask


class _LimitedLoader:
    def __init__(self, loader: DataLoader, limit: int | None) -> None:
        self.loader = loader
        self.limit = limit

    def __len__(self) -> int:
        count = len(self.loader)
        return min(count, self.limit) if self.limit is not None else count

    def __iter__(self) -> Iterator[tuple[torch.Tensor, ...]]:
        batches = iter(self.loader)
        yield from islice(batches, self.limit) if self.limit is not None else batches


class _FitOutput(io.TextIOBase):
    _batch_pattern = re.compile(
        r"epoch \d+ (?:train|val) batch \d+/\d+ loss "
        r"[0-9.eE+-]+ elapsed \d+s eta \d+s"
    )
    _epoch_pattern = re.compile(
        r"epoch=(\d+)\s+train_\w+=([0-9.eE+-]+)\s+"
        r"val_\w+=([0-9.eE+-]+)\s+lr=([0-9.eE+-]+)"
    )
    _early_pattern = re.compile(r"early_stop epoch=(\d+)\s+best_val_\w+=([0-9.eE+-]+)")

    def __init__(
        self,
        *,
        total_epochs: int,
        device: torch.device,
        fit_started: float,
    ) -> None:
        super().__init__()
        self.total_epochs = total_epochs
        self.device = device
        self.last_epoch_completed_at = fit_started
        self.best_val_loss = float("inf")
        self.history: list[dict[str, float | int | bool]] = []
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
            epoch = int(epoch_match.group(1))
            train_loss = float(epoch_match.group(2))
            val_loss = float(epoch_match.group(3))
            learning_rate = float(epoch_match.group(4))
            epoch_seconds = time.perf_counter() - self.last_epoch_completed_at
            self.last_epoch_completed_at = time.perf_counter()
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            peak_memory = (
                torch.cuda.max_memory_allocated(self.device) / (1024**3)
                if self.device.type == "cuda"
                else 0.0
            )
            self.history.append(
                {
                    "epoch": epoch,
                    "epoch_seconds": epoch_seconds,
                    "peak_gpu_memory_gb": peak_memory,
                    "best": is_best,
                    "best_val_loss": self.best_val_loss,
                }
            )
            marker = " (best)" if is_best else ""
            _log(
                f"epoch {epoch}/{self.total_epochs}: train_loss={train_loss:.6f} "
                f"val_loss={val_loss:.6f} best_val_loss={self.best_val_loss:.6f} "
                f"lr={learning_rate:.3e} epoch_seconds={epoch_seconds:.1f} "
                f"peak_gpu_memory_gb={peak_memory:.3f}{marker}"
            )
            return
        early_match = self._early_pattern.search(line)
        if early_match:
            _log(
                f"early stopping at epoch {early_match.group(1)}: "
                f"validation loss did not improve for the configured patience "
                f"(best val loss {float(early_match.group(2)):.6f})"
            )


def _load_json(path: Path) -> dict[str, Any]:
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


def _validate_target_inverse(
    target_z: np.ndarray,
    target_raw: np.ndarray,
    valid: np.ndarray,
    mean: float,
    std: float,
) -> float:
    inverse = target_z.astype(np.float64) * std + mean
    observed = np.asarray(valid, dtype=bool) & np.isfinite(target_raw)
    if not np.any(observed):
        raise ValueError("validation target inverse check has no observed cells")
    differences = np.abs(inverse[observed] - target_raw[observed])
    max_difference = float(differences.max())
    if not np.allclose(
        inverse[observed],
        target_raw[observed],
        rtol=1e-5,
        atol=1e-4,
    ):
        raise ValueError(
            "validation inverse-transform check failed: "
            f"max abs diff {max_difference:.9g}"
        )
    return max_difference


def _collect_validation_targets(
    dataset: WindowedEDataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z_targets: list[np.ndarray] = []
    raw_targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for index in range(len(dataset)):
        _, _, _, target, mask = dataset[index]
        z_targets.append(target.numpy())
        raw_targets.append(dataset.get_raw_target(index))
        masks.append(mask.numpy())
    return (
        np.stack(z_targets, axis=0),
        np.stack(raw_targets, axis=0),
        np.stack(masks, axis=0) > 0,
    )


def _predict(
    model: WindGatedSTGNN,
    loader: DataLoader,
    device: torch.device,
    static_adjacency: torch.Tensor | None,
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
            prediction = model(x, adjacency, future_meteo, **kwargs)
            if not isinstance(prediction, torch.Tensor):
                raise TypeError("WindGatedSTGNN returned a non-tensor prediction")
            predictions.append(prediction.cpu().numpy())
    return np.concatenate(predictions, axis=0)


def _write_history(
    path: Path,
    history: list[dict[str, Any]],
    timing_rows: list[dict[str, float | int | bool]],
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
    axis.set_ylabel("Masked Huber loss (standardized target)")
    axis.set_title("KnowAir validation training history")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _run(args: argparse.Namespace) -> None:
    started_at = time.perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    gpu_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "not used"
    )
    output_parent = (
        PROJECT_ROOT / "results_data_e" / "_smoke"
        if args.smoke
        else PROJECT_ROOT / "results_data_e"
    )
    output_dir = (
        output_parent / args.dataset / args.graph_mode / args.meteo_mode
        / f"seed_{args.seed}"
    )
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite run folder: {output_dir}")
    epochs = SMOKE_EPOCHS if args.smoke else (
        args.epochs if args.epochs is not None else DEFAULT_EPOCHS
    )
    if args.smoke and args.epochs not in (None, SMOKE_EPOCHS):
        raise ValueError(f"--smoke always runs exactly {SMOKE_EPOCHS} epochs")
    patience = min(EARLY_STOPPING_PATIENCE, epochs)

    _log(
        f"start dataset={args.dataset} graph_mode={args.graph_mode} "
        f"seed={args.seed} batch_size={args.batch_size} device={device} "
        f"gpu={gpu_name} output={output_dir}"
    )

    built_dir = PROJECT_ROOT / "data_e" / "built" / args.dataset
    metadata = _load_json(built_dir / "metadata.json")
    scaler = _load_json(built_dir / "scaler_stats.json")
    if metadata.get("target_transform") != "zscore":
        raise ValueError(
            f"KnowAir target transform must be zscore, got "
            f"{metadata.get('target_transform')!r}"
        )
    mean = float(scaler["mean"])
    std = float(scaler["std"])
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
        raise ValueError(f"Invalid target scaler mean/std: {mean}, {std}")
    if int(metadata["T_in"]) != HISTORY_STEPS or int(metadata["T_out"]) != HORIZON_STEPS:
        raise ValueError("Built KnowAir window dimensions differ from runner contract")
    if int(metadata["in_channels"]) != 18 or int(metadata["meteo_dim"]) != 17:
        raise ValueError("Built KnowAir feature dimensions differ from runner contract")

    seed_everything(args.seed)
    train_base = WindowedEDataset(built_dir, "train")
    val_base = WindowedEDataset(built_dir, "val")
    num_nodes = int(metadata["N"])
    if train_base.num_nodes != num_nodes or val_base.num_nodes != num_nodes:
        raise ValueError("Dataset node count does not match metadata")

    train_view = _GraphModeView(train_base, args.graph_mode)
    val_view = _GraphModeView(val_base, args.graph_mode)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader_base = DataLoader(
        train_view,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader_base = DataLoader(
        val_view,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    smoke_limit = SMOKE_BATCH_LIMIT if args.smoke else None
    train_limited = _LimitedLoader(train_loader_base, smoke_limit)
    val_limited = _LimitedLoader(val_loader_base, smoke_limit)
    _log(
        f"loaded split=train windows={len(train_base)} N={num_nodes} "
        f"batches_per_epoch={len(train_limited)}"
    )
    _log(
        f"loaded split=val windows={len(val_base)} N={num_nodes} "
        f"batches_per_epoch={len(val_limited)}"
    )
    if len(train_limited) == 0 or len(val_limited) == 0:
        raise ValueError("Train and validation splits must each contain windows")

    static_adjacency: torch.Tensor | None = None
    if args.graph_mode == "static":
        static_array = np.load(built_dir / "static_adj.npy", mmap_mode="r")
        if static_array.shape != (num_nodes, num_nodes):
            raise ValueError(
                f"static_adj shape {static_array.shape} does not match N={num_nodes}"
            )
        static_adjacency = torch.from_numpy(
            np.array(static_array, dtype=np.float32, copy=True)
        )

    model = WindGatedSTGNN(
        in_channels=18,
        num_nodes=num_nodes,
        out_steps=HORIZON_STEPS,
        meteo_dim=17,
        use_weather_lstm=False,
        use_edge_weights=args.graph_mode == "static",
        graph_mode=args.graph_mode,
        mask_offline_sources=False,
        split_clocks=False,
        residual_head=False,
        use_future_meteo=True,
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    _log(f"model built parameters={parameter_count}")

    output_dir.mkdir(parents=True, exist_ok=False)
    fit_started = time.perf_counter()
    fit_stream = _FitOutput(
        total_epochs=epochs,
        device=device,
        fit_started=fit_started,
    )
    previous_stdout = sys.stdout
    try:
        sys.stdout = fit_stream
        history = fit(
            model,
            train_limited,  # type: ignore[arg-type]
            val_limited,  # type: ignore[arg-type]
            device,
            epochs=epochs,
            patience=patience,
            learning_rate=1e-3,
            checkpoint_path=output_dir / "best.pt",
            seed=args.seed,
            loss_name="huber",
            last_checkpoint_path=output_dir / "last.pt",
            weight_decay=WEIGHT_DECAY,
            grad_clip=GRAD_CLIP,
            huber_delta=HUBER_DELTA,
            prediction_horizon=HORIZON_STEPS,
            mask_channel_index=None,
            mask_is_missing=False,
            static_adj=static_adjacency,
            station_train_mean=None,
            progress_every=args.progress_every,
        )
    finally:
        sys.stdout = previous_stdout
        fit_stream.flush()
    if not history:
        raise RuntimeError("training.fit returned no epoch history")
    if len(fit_stream.history) != len(history):
        raise RuntimeError("Could not parse all epoch progress from training.fit")

    model.eval()
    raw_predictions_z = _predict(
        model,
        val_loader_base,
        device,
        static_adjacency,
    )
    target_z, target_raw, target_mask = _collect_validation_targets(val_base)
    if raw_predictions_z.shape != target_z.shape:
        raise ValueError(
            f"prediction shape {raw_predictions_z.shape} != target shape {target_z.shape}"
        )
    inverse_check_diff = _validate_target_inverse(
        target_z,
        target_raw,
        target_mask,
        mean,
        std,
    )
    _log(f"inverse check passed (max abs diff {inverse_check_diff:.9g})")

    eval_mask_path = built_dir / "eval_node_mask.npy"
    eval_node_mask = np.load(eval_mask_path, mmap_mode="r")
    valid = apply_eval_masks(
        target_mask,
        np.asarray(eval_node_mask, dtype=bool),
    )
    valid &= np.isfinite(target_raw)
    raw_predictions = (
        raw_predictions_z.astype(np.float64) * std + mean
    ).astype(np.float32)

    _log("saving validation predictions")
    np.save(output_dir / "validation_predictions.npy", raw_predictions)
    metrics = masked_validation_metrics(
        target_raw,
        raw_predictions,
        valid,
        step_hours=int(metadata["step_hours"]),
    )
    expected_cells = int(metadata["expected_val_cells"])
    actual_cells = int(metrics["valid_cells"])
    _log(f"valid_cells = {actual_cells} (expected {expected_cells})")
    if actual_cells != expected_cells:
        raise ValueError(
            f"validation valid_cells={actual_cells}, expected {expected_cells}"
        )

    config = {
        "dataset": args.dataset,
        "graph_mode": args.graph_mode,
        "meteo_mode": args.meteo_mode,
        "seed": args.seed,
        "device": str(device),
        "batch_size": args.batch_size,
        "epochs_requested": epochs,
        "patience": patience,
        "input_channels": 18,
        "num_nodes": num_nodes,
        "history_steps": HISTORY_STEPS,
        "horizon_steps": HORIZON_STEPS,
        "step_hours": int(metadata["step_hours"]),
        "meteo_dim": 17,
        "target_transform": "zscore",
        "target_mean": mean,
        "target_std": std,
        "expected_val_cells": expected_cells,
        "smoke": bool(args.smoke),
        "model_config": {
            "in_channels": 18,
            "num_nodes": num_nodes,
            "out_steps": HORIZON_STEPS,
            "meteo_dim": 17,
            "use_weather_lstm": False,
            "use_edge_weights": args.graph_mode == "static",
            "graph_mode": args.graph_mode,
            "mask_offline_sources": False,
            "split_clocks": False,
            "residual_head": False,
            "use_future_meteo": True,
        },
        "training": {
            "loss": "huber",
            "huber_delta": HUBER_DELTA,
            "learning_rate": 1e-3,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "smoke_batch_limit": SMOKE_BATCH_LIMIT if args.smoke else None,
        },
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True, allow_nan=True)
        handle.write("\n")

    _write_history(output_dir / "history.csv", history, fit_stream.history)
    _write_loss_plot(output_dir / "loss_curves.png", history)

    git_hash = _git_hash()
    wall_seconds = time.perf_counter() - started_at
    run_log = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_hash": git_hash,
        "seed": args.seed,
        "hyperparameters": config,
        "metrics": metrics,
        "wall_clock_seconds": wall_seconds,
    }
    (output_dir / "run_log.json").write_text(
        json.dumps(run_log, indent=2, sort_keys=True, allow_nan=True) + "\n",
        encoding="utf-8",
    )

    horizons = metrics["per_horizon_mae"]
    horizon_summary = ", ".join(
        f"{horizon}={float(value):.4f}"
        for horizon, value in horizons.items()
    )
    _log(
        f"summary MAE={float(metrics['masked_mae']):.4f} "
        f"RMSE={float(metrics['masked_rmse']):.4f} "
        f"R2={float(metrics['overall_r2']):.4f} "
        f"valid_cells={actual_cells} per_horizon_MAE[{horizon_summary}]"
    )
    _log(f"total wall-clock time={wall_seconds:.1f}s output={output_dir}")


def main() -> None:
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Train the isolated KnowAir E model.")
    parser.add_argument(
        "--dataset",
        choices=("knowair_cone90", "knowair_cone45"),
        required=True,
    )
    parser.add_argument(
        "--graph-mode",
        choices=("none", "static", "dynamic"),
        default="dynamic",
    )
    parser.add_argument(
        "--meteo-mode",
        choices=("bundled",),
        default="bundled",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default=default_device)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    _run(args)


if __name__ == "__main__":
    main()
