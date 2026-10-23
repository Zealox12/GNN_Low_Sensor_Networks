import random
import math
import torch
from torch.utils.data import Dataset


class DummyAQIDataset(Dataset):
    """Generates randomized dummy data matching expected shapes.

    Produces samples with:
      - x_seq: [seq_len, num_nodes, in_features]
      - node_coords: [num_nodes, 2] (radians)
      - wind_dir_seq: [seq_len] (degrees)
      - meteo_forecast: [num_nodes, meteo_dim]
      - y_true: [num_nodes] (single-step target per node)
    """

    def __init__(self,
                 num_nodes=24,
                 seq_len=24,
                 in_features=3,
                 meteo_dim=2,
                 seed: int = 42,
                 num_samples: int = 512):
        super().__init__()
        self.num_nodes = num_nodes
        self.seq_len = seq_len
        self.in_features = in_features
        self.meteo_dim = meteo_dim
        self.num_samples = num_samples
        random.seed(seed)
        torch.manual_seed(seed)

        # static node coords in radians (uniform in Karachi bounding box approx)
        # Karachi lat: ~24.8-25.1 N, lon: ~66.8-67.2 E -> convert to radians
        lats = torch.linspace(24.8, 25.1, steps=num_nodes) * math.pi / 180.0
        lons = torch.linspace(66.8, 67.2, steps=num_nodes) * math.pi / 180.0
        self.node_coords = torch.stack([lats, lons], dim=1)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # x_seq: [seq_len, num_nodes, in_features]
        x_seq = torch.randn(self.seq_len, self.num_nodes, self.in_features) * 10.0 + 20.0

        # wind_dir_seq: [seq_len] degrees 0-360 (can later be per-node)
        wind_dir_seq = torch.rand(self.seq_len) * 360.0

        # meteo_forecast: [num_nodes, meteo_dim]
        meteo_forecast = torch.randn(self.num_nodes, self.meteo_dim)

        # y_true: [num_nodes] simple synthetic target (e.g., next-hour PM2.5)
        y_true = torch.randn(self.num_nodes) * 5.0 + 35.0

        sample = {
            'x_seq': x_seq,
            'node_coords': self.node_coords,
            'wind_dir_seq': wind_dir_seq,
            'meteo_forecast': meteo_forecast,
            'y_true': y_true,
        }
        return sample


def collate_batch(batch):
    # batch is list of samples
    x_seq = torch.stack([b['x_seq'] for b in batch], dim=0)  # [batch, seq_len, num_nodes, in_features]
    node_coords = batch[0]['node_coords']
    wind_dir_seq = torch.stack([b['wind_dir_seq'] for b in batch], dim=0)
    meteo_forecast = torch.stack([b['meteo_forecast'] for b in batch], dim=0)
    y_true = torch.stack([b['y_true'] for b in batch], dim=0)
    return x_seq, node_coords, wind_dir_seq, meteo_forecast, y_true
