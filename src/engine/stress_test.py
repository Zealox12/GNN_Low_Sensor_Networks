import copy
import torch
import numpy as np
from typing import List, Dict
from .uq import mc_dropout_predict


def apply_node_mask(x_seq: torch.Tensor, mask: torch.Tensor):
    """Mask node features in x_seq. mask: [num_nodes] boolean (True -> keep, False -> drop)

    x_seq: [batch, seq_len, num_nodes, features]
    Returns masked copy where dropped nodes set to 0.
    """
    x = x_seq.clone()
    keep_idx = mask.bool()
    x[:, :, ~keep_idx, :] = 0.0
    return x


def run_sensor_dropout_experiment(model, dataloader, device='cpu', dropout_rates: List[float]=[0.1, 0.3, 0.5], mc_samples=32):
    """For each dropout rate, randomly drop that fraction of nodes and compute MAE and predictive variance.

    Returns dict mapping dropout_rate -> {'mae': value, 'var_mean': value}
    """
    results = {}
    model = model.to(device)
    model.eval()

    for rate in dropout_rates:
        maes = []
        vars_mean = []
        for batch in dataloader:
            x_seq, node_coords, wind_dir_seq, meteo_forecast, y_true = batch
            x_seq = x_seq.to(device)
            node_coords = node_coords.to(device)
            wind_dir_seq = wind_dir_seq.to(device)
            meteo_forecast = meteo_forecast.to(device)
            y_true = y_true.to(device)

            batch_size, seq_len, num_nodes, _ = x_seq.shape

            # create random mask per batch: for stress test use same mask across time
            keep_prob = 1.0 - rate
            mask = (torch.rand(num_nodes, device=device) < keep_prob)

            x_masked = apply_node_mask(x_seq, mask)

            mean, var = mc_dropout_predict(model, {
                'x_seq': x_masked,
                'node_coords': node_coords,
                'wind_dir_seq': wind_dir_seq,
                'meteo_forecast': meteo_forecast
            }, n_samples=mc_samples)

            pred = mean[..., 0]
            maes.append(torch.mean(torch.abs(pred - y_true)).item())
            vars_mean.append(var.mean().item())

        results[rate] = {'mae': float(np.mean(maes)), 'var_mean': float(np.mean(vars_mean))}

    return results
