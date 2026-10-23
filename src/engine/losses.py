import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedHuberLoss(nn.Module):
    """Huber loss averaged over observed targets only."""

    def __init__(self, delta: float = 1.0) -> None:
        super().__init__()
        if delta <= 0:
            raise ValueError("delta must be positive")
        self.delta = delta

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        assert prediction.shape == target.shape == mask.shape
        # Sanitize NaNs before the error path; never multiply NaN errors by zero.
        clean_target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        valid = mask.bool()
        point_loss = F.huber_loss(prediction, clean_target, delta=self.delta, reduction="none")
        masked_loss = torch.where(valid, point_loss, torch.zeros_like(point_loss))
        denominator = valid.sum().clamp_min(1).to(dtype=prediction.dtype)
        return masked_loss.sum() / denominator


class MaskedMSELoss(nn.Module):
    """MSE averaged over observed targets only."""

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        assert prediction.shape == target.shape == mask.shape
        clean_target = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
        valid = mask.bool()
        squared_error = (prediction - clean_target).square()
        masked_error = torch.where(valid, squared_error, torch.zeros_like(squared_error))
        denominator = valid.sum().clamp_min(1).to(dtype=prediction.dtype)
        return masked_error.sum() / denominator