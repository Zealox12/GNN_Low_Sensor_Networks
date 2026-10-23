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
