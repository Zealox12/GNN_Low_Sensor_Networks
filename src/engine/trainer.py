import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict

from ..models.wind_gated_stgnn import WindGatedSTGNN


def mae(pred, target):
    return torch.mean(torch.abs(pred - target))


def rmse(pred, target):
    return torch.sqrt(torch.mean((pred - target) ** 2))


def r2_score(pred, target):
    target_mean = torch.mean(target)
    ss_res = torch.sum((target - pred) ** 2)
    ss_tot = torch.sum((target - target_mean) ** 2)
    return 1.0 - (ss_res / (ss_tot + 1e-12))


def extreme_metrics(pred, target, threshold=100.0):
    pred_extreme = pred >= threshold
    target_extreme = target >= threshold
    true_positive = torch.sum(pred_extreme & target_extreme).float()
    false_positive = torch.sum(pred_extreme & ~target_extreme).float()
    false_negative = torch.sum(~pred_extreme & target_extreme).float()
    true_negative = torch.sum(~pred_extreme & ~target_extreme).float()

    return {
        'tpr': (true_positive / (true_positive + false_negative + 1e-12)).item(),
        'far': (false_positive / (true_positive + false_positive + 1e-12)).item(),
        'fpr': (false_positive / (false_positive + true_negative + 1e-12)).item(),
    }


class Trainer:
    def __init__(self, model: WindGatedSTGNN, device='cpu', learning_rate=1e-5, extreme_threshold=100.0):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.HuberLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.extreme_threshold = extreme_threshold

    def train_epoch(self, dataloader: DataLoader):
        self.model.train()
        total_loss = 0.0
        n = 0
        for x_seq, node_coords, wind_dir_seq, meteo_forecast, y_true in dataloader:
            # move to device
            x_seq = x_seq.to(self.device)
            node_coords = node_coords.to(self.device)
            wind_dir_seq = wind_dir_seq.to(self.device)
            meteo_forecast = meteo_forecast.to(self.device)
            y_true = y_true.to(self.device)

            # forward
            y_pred = self.model(x_seq, node_coords, wind_dir_seq, meteo_forecast)

            # y_pred: [batch, num_nodes, out_dim]
            # y_true: [batch, num_nodes]
            # align shapes for loss
            y_pred_scalar = y_pred[..., 0]
            loss = self.criterion(y_pred_scalar, y_true)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * x_seq.size(0)
            n += x_seq.size(0)

        return total_loss / (n + 1e-12)

    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        with torch.no_grad():
            losses = []
            predictions = []
            targets = []
            total_mae = 0.0
            total_rmse = 0.0
            n = 0
            for x_seq, node_coords, wind_dir_seq, meteo_forecast, y_true in dataloader:
                x_seq = x_seq.to(self.device)
                node_coords = node_coords.to(self.device)
                wind_dir_seq = wind_dir_seq.to(self.device)
                meteo_forecast = meteo_forecast.to(self.device)
                y_true = y_true.to(self.device)

                y_pred = self.model(x_seq, node_coords, wind_dir_seq, meteo_forecast)
                y_pred_scalar = y_pred[..., 0]

                losses.append(self.criterion(y_pred_scalar, y_true).item() * x_seq.size(0))
                predictions.append(y_pred_scalar)
                targets.append(y_true)
                total_mae += mae(y_pred_scalar, y_true).item() * x_seq.size(0)
                total_rmse += rmse(y_pred_scalar, y_true).item() * x_seq.size(0)
                n += x_seq.size(0)

            all_predictions = torch.cat(predictions)
            all_targets = torch.cat(targets)
            event_metrics = extreme_metrics(all_predictions, all_targets, self.extreme_threshold)
            return {
                'loss': sum(losses) / (n + 1e-12),
                'mae': total_mae / (n + 1e-12),
                'rmse': total_rmse / (n + 1e-12),
                'r2': r2_score(all_predictions, all_targets).item(),
                **event_metrics,
            }

    def fit(self, train_loader: DataLoader, validation_loader: DataLoader, epochs=200, patience=5):
        best_val_loss = float('inf')
        best_state = None
        epochs_without_improvement = 0
        history = []

        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            metrics = self.validate(validation_loader)
            history.append({'epoch': epoch + 1, 'loss': train_loss, **metrics})
            print(
                f"Epoch {epoch + 1}: loss={train_loss:.4f} mae={metrics['mae']:.4f} "
                f"rmse={metrics['rmse']:.4f} r2={metrics['r2']:.4f}"
            )

            if metrics['loss'] < best_val_loss:
                best_val_loss = metrics['loss']
                best_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return history
