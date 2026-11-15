import random
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.engine.losses import MaskedHuberLoss, MaskedMSELoss
from src.models.wind_gated_stgnn import WindGatedSTGNN


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(
    model: WindGatedSTGNN,
    dataloader: DataLoader,
    device: torch.device,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    is_training = optimizer is not None
    model.train(is_training)
    forecast_loss_sum = 0.0
    weather_loss_sum = 0.0
    valid_count = 0
    weather_value_count = 0

    for x, adjacency, future_meteo, target, mask in dataloader:
        x = x.to(device, non_blocking=True)
        adjacency = adjacency.to(device, non_blocking=True)
        future_meteo = future_meteo.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        valid = int(mask.sum().item())

        if is_training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_training):
            if model.use_weather_lstm:
                prediction, predicted_weather = model(
                    x, adjacency, None, return_weather_prediction=True
                )
                forecast_loss = criterion(prediction, target, mask)
                weather_loss = F.mse_loss(predicted_weather, future_meteo)
                loss = forecast_loss + model.weather_loss_weight * weather_loss
            else:
                prediction = model(x, adjacency, future_meteo)
                forecast_loss = criterion(prediction, target, mask)
                weather_loss = forecast_loss.new_zeros(())
                loss = forecast_loss
            if is_training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        forecast_loss_sum += float(forecast_loss.detach()) * valid
        if model.use_weather_lstm:
            weather_count = future_meteo.numel()
            weather_loss_sum += float(weather_loss.detach()) * weather_count
            weather_value_count += weather_count
        valid_count += valid

    forecast_loss_value = forecast_loss_sum / max(valid_count, 1)
    weather_loss_value = weather_loss_sum / max(weather_value_count, 1)
    return {
        "loss": forecast_loss_value + model.weather_loss_weight * weather_loss_value,
        "forecast_loss": forecast_loss_value,
        "weather_loss": weather_loss_value,
        "observed_targets": float(valid_count),
    }


def fit(
    model: WindGatedSTGNN,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    patience: int,
    learning_rate: float,
    checkpoint_path: Path,
    seed: int,
    loss_name: str = "huber",
    weather_loss_weight: float = 1.0,
    last_checkpoint_path: Path | None = None,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    huber_delta: float = 1.0,
) -> list[dict[str, Any]]:
    seed_everything(seed)
    if not math.isfinite(weather_loss_weight) or weather_loss_weight < 0:
        raise ValueError("weather_loss_weight must be finite and non-negative")
    if loss_name == "huber":
        criterion = MaskedHuberLoss(delta=huber_delta)
    elif loss_name == "mse":
        criterion = MaskedMSELoss()
    else:
        raise ValueError(f"unsupported loss: {loss_name}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(1, patience // 3)
    )
    model.to(device)
    model.weather_loss_weight = weather_loss_weight
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, device, criterion, optimizer, grad_clip=grad_clip
        )
        val_metrics = run_epoch(model, val_loader, device, criterion)
        scheduler.step(val_metrics["loss"])
        gpu_memory: dict[str, float] = {}
        memory_log = ""
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            allocated_gb = torch.cuda.memory_allocated(device) / (1024**3)
            max_allocated_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
            gpu_memory = {
                "gpu_memory_allocated_gb": allocated_gb,
                "gpu_max_memory_allocated_gb": max_allocated_gb,
            }
            memory_log = (
                f" gpu_memory_allocated_gb={allocated_gb:.3f}"
                f" gpu_max_memory_allocated_gb={max_allocated_gb:.3f}"
            )
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_forecast_loss": train_metrics["forecast_loss"],
            "val_forecast_loss": val_metrics["forecast_loss"],
            "train_weather_loss": train_metrics["weather_loss"],
            "val_weather_loss": val_metrics["weather_loss"],
            "weather_mode": (
                "predicted future weather (weather LSTM)"
                if model.use_weather_lstm
                else "oracle future weather (ERA5 actuals)"
            ),
            **gpu_memory,
        }
        history.append(row)
        checkpoint_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        checkpoint_payload = {
            "model_state_dict": checkpoint_state,
            "epoch": epoch,
            "val_loss": val_metrics["loss"],
            "loss_name": loss_name,
            "seed": seed,
            "use_weather_lstm": model.use_weather_lstm,
            "weather_loss_weight": weather_loss_weight,
            "weather_mode": row["weather_mode"],
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
            "huber_delta": huber_delta,
            "model_config": {
                "in_features": model.in_features,
                "gat_hidden": 16,
                "gat_out": 16,
                "gat_heads": 2,
                "lstm_hidden": 32,
                "gru_hidden": 64,
                "meteo_dim": 2,
                "prediction_horizon": 24,
                "dropout": 0.1,
                "use_graph": model.use_graph,
                "use_attention": model.temporal.use_attention,
                "use_future_meteo": model.fusion.use_future_meteo,
                "use_weather_lstm": model.use_weather_lstm,
                "weather_loss_weight": weather_loss_weight,
            },
        }
        if last_checkpoint_path is not None:
            last_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint_payload, last_checkpoint_path)
        print(
            f"epoch={epoch:03d} train_{loss_name}={row['train_loss']:.6f} "
            f"val_{loss_name}={row['val_loss']:.6f} lr={row['learning_rate']:.2e}"
            f"{memory_log}"
        )

        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            best_state = checkpoint_state
            stale_epochs = 0
            checkpoint_payload["val_loss"] = best_loss
            torch.save(checkpoint_payload, checkpoint_path)
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"early_stop epoch={epoch} best_val_{loss_name}={best_loss:.6f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history