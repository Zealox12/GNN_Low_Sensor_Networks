from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class WindowedBeijingDataset(Dataset[tuple[torch.Tensor, ...]]):
    """Slice split-local Beijing arrays into training windows without caching windows."""

    def __init__(
        self,
        built_dir: str | Path,
        split: str,
        *,
        allow_test: bool = False,
    ) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError(
                f"split must be 'train', 'validation', or 'test'; got {split!r}"
            )
        if split == "test" and not allow_test:
            raise PermissionError(
                "Beijing test split is locked; pass allow_test=True explicitly."
            )

        self.built_dir = Path(built_dir)
        self.split = split
        self.split_dir = self.built_dir / split
        metadata_path = self.built_dir / "metadata.json"
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8-sig")
        )
        if not isinstance(metadata, dict):
            raise ValueError(f"Expected a JSON object in {metadata_path}")
        self.metadata: dict[str, Any] = metadata

        self.history_steps = int(self.metadata["T_in"])
        self.horizon_steps = int(self.metadata["T_out"])
        self.num_nodes = int(self.metadata["N"])
        self.in_channels = int(self.metadata["in_channels"])
        self.meteo_dim = int(self.metadata["meteo_dim"])
        self.mask_channel_index = int(self.metadata["mask_channel_index"])
        self.mask_is_missing = bool(self.metadata["mask_is_missing"])
        self.pm25_channel_index = int(self.metadata["pm25_channel_index"])

        self.x_features = self._load("X_features.npy")
        self.f_meteo = self._load("F_meteo.npy")
        self.y_target_z = self._load("Y_target_z.npy")
        self.pm25_raw = self._load("PM25_raw.npy")
        self.m_mask = self._load("M_mask.npy")
        self.y_mask = self._load("Y_mask.npy")
        dense_mask_path = self.split_dir / "Y_mask_dense.npy"
        self.y_mask_dense = (
            np.load(dense_mask_path, mmap_mode="r", allow_pickle=False)
            if dense_mask_path.is_file()
            else None
        )
        self.wind_graphs = self._load("Wind_Graphs.npy")
        self.timestamps = self._load("timestamps.npy")
        self.sample_start_indices = self._load("sample_start_indices.npy")
        self.eval_node_mask = np.load(
            self.built_dir / "eval_node_mask.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

        self._validate_arrays()

    def _load(self, filename: str) -> np.ndarray:
        return np.load(
            self.split_dir / filename,
            mmap_mode="r",
            allow_pickle=False,
        )

    def _validate_arrays(self) -> None:
        if self.x_features.ndim != 3:
            raise ValueError(
                f"X_features must have shape (T,N,C), got {self.x_features.shape}"
            )
        time_count, node_count, channel_count = self.x_features.shape
        if (node_count, channel_count) != (self.num_nodes, self.in_channels):
            raise ValueError(
                "X_features dimensions do not match metadata: "
                f"got N={node_count}, C={channel_count}; expected "
                f"N={self.num_nodes}, C={self.in_channels}"
            )
        if self.f_meteo.shape != (time_count, node_count, self.meteo_dim):
            raise ValueError(
                "F_meteo shape does not match metadata and X_features: "
                f"{self.f_meteo.shape}"
            )

        node_shape = (time_count, node_count)
        for name, array in (
            ("Y_target_z", self.y_target_z),
            ("PM25_raw", self.pm25_raw),
            ("M_mask", self.m_mask),
            ("Y_mask", self.y_mask),
        ):
            if array.shape != node_shape:
                raise ValueError(f"{name} must have shape {node_shape}, got {array.shape}")
        if self.y_mask_dense is not None and self.y_mask_dense.shape != node_shape:
            raise ValueError(
                f"Y_mask_dense must have shape {node_shape}, "
                f"got {self.y_mask_dense.shape}"
            )
        if self.wind_graphs.shape != (time_count, node_count, node_count):
            raise ValueError(
                "Wind_Graphs must have shape "
                f"(T,N,N), got {self.wind_graphs.shape}"
            )
        if self.wind_graphs.dtype != np.uint8:
            raise TypeError(f"Wind_Graphs must be uint8, got {self.wind_graphs.dtype}")
        if self.timestamps.shape != (time_count,):
            raise ValueError(
                f"timestamps must have shape ({time_count},), got {self.timestamps.shape}"
            )
        if self.sample_start_indices.ndim != 1 or not np.issubdtype(
            self.sample_start_indices.dtype, np.integer
        ):
            raise TypeError("sample_start_indices must be a one-dimensional integer array")
        if self.eval_node_mask.shape != (node_count,):
            raise ValueError(
                f"eval_node_mask must have shape ({node_count},), "
                f"got {self.eval_node_mask.shape}"
            )
        if int(np.count_nonzero(self.eval_node_mask)) != len(
            self.metadata["target_station_ids"]
        ):
            raise ValueError("eval_node_mask count differs from target_station_ids")
        if not 0 <= self.pm25_channel_index < channel_count:
            raise ValueError("pm25_channel_index is outside X_features")
        if not 0 <= self.mask_channel_index < channel_count:
            raise ValueError("mask_channel_index is outside X_features")
        channel_order = self.metadata.get("channel_order", [])
        if (
            len(channel_order) != channel_count
            or channel_order[self.pm25_channel_index] != "pm25_dense_z"
            or channel_order[self.mask_channel_index] != "imputed_flag"
        ):
            raise ValueError("Beijing channel_order does not identify PM2.5 and mask channels")
        if not self.mask_is_missing:
            raise ValueError("Beijing imputed_flag must be marked mask_is_missing=true")

        if self.sample_start_indices.size:
            max_start = int(np.max(self.sample_start_indices))
            min_start = int(np.min(self.sample_start_indices))
            max_valid_start = time_count - self.history_steps - self.horizon_steps
            if min_start < 0 or max_start > max_valid_start:
                raise ValueError(
                    "sample_start_indices include a window outside the "
                    f"{self.split!r} split"
                )
        expected_windows = self.metadata.get("window_counts", {}).get(self.split)
        if expected_windows is not None and len(self) != int(expected_windows):
            raise ValueError(
                f"{self.split} has {len(self)} windows; metadata specifies "
                f"{expected_windows}"
            )

    def __len__(self) -> int:
        return int(self.sample_start_indices.size)

    def _target_bounds(self, index: int) -> tuple[int, int]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        start = int(self.sample_start_indices[index]) + self.history_steps
        return start, start + self.horizon_steps

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        if index < 0 or index >= len(self):
            raise IndexError(index)
        start = int(self.sample_start_indices[index])
        history_end = start + self.history_steps
        target_end = history_end + self.horizon_steps

        x = np.array(self.x_features[start:history_end], copy=True)
        availability = np.asarray(self.m_mask[start:history_end])
        imputed_flag = 1.0 - availability
        if not np.array_equal(x[..., self.mask_channel_index], imputed_flag):
            raise ValueError(
                "X_features mask channel does not match "
                "imputed_flag = 1 - M_mask"
            )
        x[..., self.mask_channel_index] = imputed_flag

        target_mask = np.array(
            self.y_mask[history_end:target_end],
            dtype=np.float32,
            copy=True,
        )
        target_mask *= np.asarray(self.eval_node_mask, dtype=np.float32)[None, :]

        adjacency = np.array(
            self.wind_graphs[start:history_end],
            dtype=np.float32,
            copy=True,
        )
        future_meteo = np.array(
            self.f_meteo[history_end:target_end],
            dtype=np.float32,
            copy=True,
        )
        target = np.array(
            self.y_target_z[history_end:target_end],
            dtype=np.float32,
            copy=True,
        )
        return (
            torch.from_numpy(x),
            torch.from_numpy(adjacency),
            torch.from_numpy(future_meteo),
            torch.from_numpy(target),
            torch.from_numpy(target_mask),
        )

    def get_raw_target(self, index: int) -> np.ndarray:
        """Return the raw-unit target window corresponding to an item."""
        start, end = self._target_bounds(index)
        return np.array(self.pm25_raw[start:end], copy=True)

    def get_target_z(self, index: int) -> np.ndarray:
        """Return the standardized dense target window corresponding to an item."""
        start, end = self._target_bounds(index)
        return np.array(self.y_target_z[start:end], copy=True)

    def get_target_mask(self, index: int, *, dense: bool = False) -> np.ndarray:
        """Return the observed or dense-graded target mask before eval-node masking."""
        start, end = self._target_bounds(index)
        source = self.y_mask_dense if dense else self.y_mask
        if source is None:
            raise ValueError("Y_mask_dense is not available in this built dataset")
        return np.array(source[start:end], dtype=bool, copy=True)
