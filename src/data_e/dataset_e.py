from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


HISTORY_STEPS = 8
HORIZON_STEPS = 8
INPUT_CHANNELS = 18
METEO_CHANNELS = 17


class WindowedEDataset(Dataset[tuple[torch.Tensor, ...]]):
    """Slice E history/forecast windows from split-local continuous arrays."""

    def __init__(
        self,
        built_dir: str | Path,
        split: str,
        *,
        allow_test: bool = False,
    ) -> None:
        normalized_split = "val" if split == "validation" else split
        if normalized_split not in {"train", "val", "test"}:
            raise ValueError(f"split must be train, val, or test; got {split!r}")
        if normalized_split == "test" and not allow_test:
            raise PermissionError(
                "Dataset E test split is locked; pass allow_test=True explicitly."
            )

        self.built_dir = Path(built_dir)
        self.split = normalized_split
        split_dir = self.built_dir / normalized_split
        if normalized_split == "val" and not split_dir.is_dir():
            split_dir = self.built_dir / "validation"
        self.split_dir = split_dir

        self.x_features = np.load(
            split_dir / "X_features.npy", mmap_mode="r"
        )
        self.f_meteo = np.load(split_dir / "F_meteo.npy", mmap_mode="r")
        self.pm25_raw = np.load(split_dir / "PM25_raw.npy", mmap_mode="r")
        self.m_mask = np.load(split_dir / "M_mask.npy", mmap_mode="r")
        self.y_mask = np.load(split_dir / "Y_mask.npy", mmap_mode="r")
        self.wind_graphs = np.load(
            split_dir / "Wind_Graphs.npy", mmap_mode="r"
        )
        self.sample_start_indices = np.load(
            split_dir / "sample_start_indices.npy", mmap_mode="r"
        )

        if self.x_features.ndim != 3:
            raise ValueError(
                f"X_features must have shape (T,N,{INPUT_CHANNELS}), "
                f"got {self.x_features.shape}"
            )
        time_count, self.num_nodes, channel_count = self.x_features.shape
        if channel_count != INPUT_CHANNELS:
            raise ValueError(
                f"X_features requires {INPUT_CHANNELS} channels, got {channel_count}"
            )
        if self.f_meteo.shape != (time_count, self.num_nodes, METEO_CHANNELS):
            raise ValueError(
                f"F_meteo must have shape "
                f"(T,N,{METEO_CHANNELS}), got {self.f_meteo.shape}"
            )
        expected_node_shape = (time_count, self.num_nodes)
        for name, array in (
            ("PM25_raw", self.pm25_raw),
            ("M_mask", self.m_mask),
            ("Y_mask", self.y_mask),
        ):
            if array.shape != expected_node_shape:
                raise ValueError(
                    f"{name} must have shape {expected_node_shape}, got {array.shape}"
                )
        if self.wind_graphs.shape != (
            time_count,
            self.num_nodes,
            self.num_nodes,
        ):
            raise ValueError(
                "Wind_Graphs must have shape "
                f"(T,N,N), got {self.wind_graphs.shape}"
            )
        if self.wind_graphs.dtype != np.uint8:
            raise TypeError(
                f"Wind_Graphs must be uint8, got {self.wind_graphs.dtype}"
            )
        if self.sample_start_indices.ndim != 1:
            raise ValueError("sample_start_indices must be one-dimensional")
        if not np.issubdtype(self.sample_start_indices.dtype, np.integer):
            raise TypeError("sample_start_indices must contain integers")
        if self.sample_start_indices.size:
            final_start = (
                time_count - HISTORY_STEPS - HORIZON_STEPS
            )
            if (
                int(self.sample_start_indices.min()) < 0
                or int(self.sample_start_indices.max()) > final_start
            ):
                raise ValueError(
                    "sample_start_indices contain a window outside this split"
                )

    def __len__(self) -> int:
        return int(self.sample_start_indices.size)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        start = int(self.sample_start_indices[index])
        history_end = start + HISTORY_STEPS
        target_end = history_end + HORIZON_STEPS
        x = torch.from_numpy(
            np.array(self.x_features[start:history_end], copy=True)
        )
        adjacency = torch.from_numpy(
            np.array(
                self.wind_graphs[start:history_end],
                dtype=np.float32,
                copy=True,
            )
        )
        future_meteo = torch.from_numpy(
            np.array(self.f_meteo[history_end:target_end], copy=True)
        )
        target = torch.from_numpy(
            np.array(
                self.x_features[history_end:target_end, :, 0],
                copy=True,
            )
        )
        mask = torch.from_numpy(
            np.array(self.y_mask[history_end:target_end], dtype=np.float32, copy=True)
        )
        return x, adjacency, future_meteo, target, mask

    def get_raw_target(self, index: int) -> np.ndarray:
        """Return the raw-unit target window corresponding to an item."""
        start = int(self.sample_start_indices[index])
        target_start = start + HISTORY_STEPS
        target_end = target_start + HORIZON_STEPS
        return np.array(self.pm25_raw[target_start:target_end], copy=True)

