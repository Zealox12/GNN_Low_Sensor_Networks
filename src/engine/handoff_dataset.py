from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.engine.continuous_dataset import _station_coordinates
from src.engine.graph_builder import static_distance_adjacency

DEFAULT_DATA_DIR = Path("data/processed/data_A_baseline")


def normalize_split(split: str) -> str:
    return "validation" if split == "val" else split


def require_development_split(split: str) -> str:
    normalized = normalize_split(split)
    if normalized not in {"train", "validation"}:
        raise PermissionError(
            f"Development code may not access the {normalized!r} split."
        )
    return normalized


class HandoffDataset(Dataset):
    """Load one prepared handoff split as (X, A, Fmeteo, Y, M)."""

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        split: str = "train",
        *,
        allow_test_split: bool = False,
        graph_mode: str = "dynamic",
    ) -> None:
        split = normalize_split(split)
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"split must be train, val, or test; got {split!r}")
        if split == "test" and not allow_test_split:
            raise PermissionError(
                "The test split is locked during development; use the approved "
                "scripts/run_final_test.py command after creating LOCKED_CONFIG.json."
            )
        if graph_mode not in {"dynamic", "static"}:
            raise ValueError(f"graph_mode must be 'dynamic' or 'static', got {graph_mode!r}")

        split_dir = Path(data_dir) / split
        self.graph_mode = graph_mode
        self.x = np.load(split_dir / "X_history.npy", mmap_mode="r")
        if graph_mode == "dynamic":
            self.adjacency = np.load(split_dir / "Wind_Graphs.npy", mmap_mode="r")
        else:
            self.static_adjacency = static_distance_adjacency(
                _station_coordinates(Path(data_dir), 5)
            )
        self.future_meteo = np.load(split_dir / "Future_Meteo.npy", mmap_mode="r")
        self.y = np.load(split_dir / "Y_target.npy", mmap_mode="r")
        self.mask = np.load(split_dir / "Y_mask.npy", mmap_mode="r")

        sample_count = self.x.shape[0]
        assert self.x.ndim == 4 and self.x.shape[1:] == (24, 5, 7), self.x.shape
        if graph_mode == "dynamic":
            assert self.adjacency.shape == (sample_count, 24, 5, 5), self.adjacency.shape
        assert self.future_meteo.shape == (sample_count, 24, 5, 2), self.future_meteo.shape
        assert self.y.shape == (sample_count, 24, 5), self.y.shape
        assert self.mask.shape == self.y.shape, self.mask.shape
        assert self.x.dtype == np.float32
        if graph_mode == "dynamic":
            assert self.adjacency.dtype == np.int8
        assert self.future_meteo.dtype == np.float32
        assert self.y.dtype == np.float32 and self.mask.dtype == np.float32

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        # Copy mmap slices so tensors own writable memory and work cleanly with PyTorch.
        x = torch.from_numpy(np.array(self.x[index], copy=True))  # (24, 5, 7)
        if self.graph_mode == "dynamic":
            adjacency = torch.from_numpy(
                np.array(self.adjacency[index], copy=True)
            )  # (24, 5, 5)
        else:
            history_mask = 1.0 - x[..., 6].numpy()
            if not np.isin(history_mask, (0.0, 1.0)).all():
                raise ValueError("imputed_flag must be binary in static graph mode")
            adjacency_array = np.broadcast_to(
                self.static_adjacency, (24, 5, 5)
            ).copy()
            adjacency_array *= history_mask[:, None, :]
            diagonal = np.arange(5)
            adjacency_array[:, diagonal, diagonal] = 1.0
            adjacency = torch.from_numpy(adjacency_array)
        future_meteo = torch.from_numpy(np.array(self.future_meteo[index], copy=True))  # (24, 5, 2)
        y = torch.from_numpy(np.array(self.y[index], copy=True))  # (24, 5), may contain NaN
        mask = torch.from_numpy(np.array(self.mask[index], copy=True))  # (24, 5)

        assert x.shape == (24, 5, 7) and x.dtype == torch.float32
        assert adjacency.shape == (24, 5, 5)
        if self.graph_mode == "dynamic":
            assert adjacency.dtype == torch.int8
        else:
            assert adjacency.dtype == torch.float32
        assert future_meteo.shape == (24, 5, 2) and future_meteo.dtype == torch.float32
        assert y.shape == (24, 5) and mask.shape == (24, 5)
        assert y.dtype == torch.float32 and mask.dtype == torch.float32
        return x, adjacency, future_meteo, y, mask


def make_handoff_dataloader(
    split: str,
    batch_size: int = 32,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    num_workers: int = 0,
) -> DataLoader:
    """Create a chronological, non-shuffling DataLoader for one split."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    dataset = HandoffDataset(data_dir=data_dir, split=require_development_split(split))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    batch = next(iter(loader))
    x, adjacency, future_meteo, y, mask = batch
    assert x.shape[1:] == (24, 5, 7), x.shape
    assert adjacency.shape[1:] == (24, 5, 5), adjacency.shape
    assert future_meteo.shape[1:] == (24, 5, 2), future_meteo.shape
    assert y.shape[1:] == (24, 5) and mask.shape == y.shape
    assert x.dtype == torch.float32 and adjacency.dtype == torch.int8
    assert future_meteo.dtype == torch.float32
    assert y.dtype == torch.float32 and mask.dtype == torch.float32
    return loader