import torch
import torch.nn.functional as F
from typing import Callable


def mc_dropout_predict(model: Callable, inputs: dict, n_samples: int = 32):
    """Run multiple stochastic forward passes with dropout enabled to estimate predictive mean and variance.

    inputs: dict of inputs to pass to model (x_seq, node_coords, wind_dir_seq, meteo_forecast)
    Returns: mean, var tensors matching model output shape
    """
    model.train()  # enable dropout
    preds = []
    with torch.no_grad():
        for _ in range(n_samples):
            out = model(**inputs)
            preds.append(out.unsqueeze(0))
    preds = torch.cat(preds, dim=0)
    mean = preds.mean(dim=0)
    var = preds.var(dim=0)
    model.eval()
    return mean, var
