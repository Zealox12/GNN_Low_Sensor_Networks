from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from scripts.build_variants import reconstruct_wind_graphs


HISTORY_HOURS = 24
HORIZON_HOURS = 24
WINDOW_STRIDE = 1
STATION_COUNT = 5


def _station_coordinates(
    data_dir: Path, station_count: int = STATION_COUNT
) -> np.ndarray:
    with (data_dir / "stations_selected.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        rows = sorted(csv.DictReader(file), key=lambda row: int(row["node_id"]))
    if len(rows) != station_count:
        raise ValueError(f"expected {station_count} stations, found {len(rows)}")
    return np.asarray(
        [
            [float(row["latitude"]), float(row["longitude"])]
            for row in rows
        ],
        dtype=np.float64,
    )


def wind_uv_to_graphs(
    wind_uv: np.ndarray,
    station_coordinates: np.ndarray,
    half_angle_deg: float = 45.0,
) -> np.ndarray:
    """Rebuild wind-toward graphs from raw east/north UV."""
    vectors = np.asarray(wind_uv, dtype=np.float64)
    if (
        vectors.ndim != 3
        or vectors.shape[1:] != (station_coordinates.shape[0], 2)
    ):
        raise ValueError(
            "Wind_UV must have shape "
            f"(time,{station_coordinates.shape[0]},2), got {vectors.shape}"
        )
    if not np.isfinite(vectors).all():
        raise ValueError("Wind_UV contains non-finite values")

    speed = np.hypot(vectors[..., 0], vectors[..., 1])
    direction_toward = np.rad2deg(
        np.arctan2(vectors[..., 0], vectors[..., 1])
    ) % 360.0
    direction_from = (direction_toward + 180.0) % 360.0
    direction_from[speed == 0] = np.nan
    return reconstruct_wind_graphs(
        station_coordinates,
        direction_from,
        half_angle_deg=half_angle_deg,
    )


def wind_features_to_graphs(
    x_features: np.ndarray,
    station_coordinates: np.ndarray,
    half_angle_deg: float = 45.0,
) -> np.ndarray:
    """Rebuild graphs from the stored sine/cosine wind-direction channels."""
    features = np.asarray(x_features)
    if (
        features.ndim != 3
        or features.shape[1] != station_coordinates.shape[0]
        or features.shape[2] < 6
    ):
        raise ValueError(
            "X_features must have shape (time,nodes,channels>=6) matching "
            f"{station_coordinates.shape[0]} station coordinates; got {features.shape}"
        )
    direction_sin = features[..., 4].astype(np.float64, copy=False)
    direction_cos = features[..., 5].astype(np.float64, copy=False)
    direction_from = (
        np.rad2deg(np.arctan2(direction_sin, direction_cos)) % 360.0
    )
    unavailable = (direction_sin == 0.0) & (direction_cos == 0.0)
    direction_from[unavailable] = np.nan
    return reconstruct_wind_graphs(
        station_coordinates,
        direction_from,
        half_angle_deg=half_angle_deg,
    )


def compare_d_f_graphs(
    d_graphs: np.ndarray,
    f_wind_uv: np.ndarray,
    station_coordinates: np.ndarray,
) -> dict[str, int | float]:
    expected = np.asarray(d_graphs)
    rebuilt = wind_uv_to_graphs(f_wind_uv, station_coordinates)
    if expected.shape != rebuilt.shape:
        raise ValueError(
            f"D and rebuilt F graph shapes differ: {expected.shape} vs {rebuilt.shape}"
        )
    mismatch = expected != rebuilt
    zero_speed_sources = np.hypot(
        f_wind_uv[..., 0], f_wind_uv[..., 1]
    ) == 0
    zero_speed_mismatch = mismatch & zero_speed_sources[..., None]
    total = int(mismatch.size)
    mismatch_count = int(mismatch.sum())
    return {
        "entries": total,
        "identical_entries": total - mismatch_count,
        "identical_fraction": float(1.0 - mismatch_count / total) if total else 1.0,
        "mismatches": mismatch_count,
        "zero_speed_mismatches": int(zero_speed_mismatch.sum()),
    }


class ContinuousWindowDataset(Dataset):
    """Create split-local 24-hour history/forecast windows from continuous arrays."""

    def __init__(
        self,
        data_dir: str | Path,
        variant: str,
        split: str,
        *,
        channel_count: int,
        station_count: int = STATION_COUNT,
        wind_cone_half_angle: float | None = None,
    ) -> None:
        normalized_split = "validation" if split == "val" else split
        if normalized_split not in {"train", "validation"}:
            if normalized_split == "test":
                raise PermissionError(
                    "The test split is locked during development; continuous "
                    "windows may only be created for train or validation."
                )
            raise ValueError(
                f"split must be train or validation; got {split!r}"
            )
        if variant not in {"D", "F", "E_dense", "E_sparse"}:
            raise ValueError(
                f"continuous windows are not available for {variant!r}"
            )
        expected_channel_count = 11 if variant == "F" else 7
        if channel_count != expected_channel_count:
            raise ValueError(
                f"{variant} requires {expected_channel_count} channels, "
                f"got {channel_count}"
            )
        if wind_cone_half_angle is not None:
            if variant not in {"D", "F"}:
                raise ValueError(
                    "wind_cone_half_angle is supported only for variants D and F"
                )
            if (
                not np.isfinite(wind_cone_half_angle)
                or not 0.0 <= wind_cone_half_angle <= 180.0
            ):
                raise ValueError(
                    "wind_cone_half_angle must be finite and between 0 and 180"
                )

        self.data_dir = Path(data_dir)
        self.variant = variant
        self.split = normalized_split
        self.channel_count = channel_count
        self.station_count = station_count
        split_dir = self.data_dir / normalized_split
        self.x_features = np.load(split_dir / "X_features.npy")
        self.mask = np.load(split_dir / "M_mask.npy")
        self.target_raw = np.load(split_dir / "PM25_raw.npy")
        self.timestamps = np.load(split_dir / "timestamps.npy")

        if (
            self.x_features.ndim != 3
            or self.x_features.shape[1:] != (station_count, channel_count)
        ):
            raise ValueError(
                "X_features expected "
                f"(T,{station_count},{channel_count}), got {self.x_features.shape}"
            )
        time_count = self.x_features.shape[0]
        if self.mask.shape != (time_count, station_count):
            raise ValueError(f"M_mask has unexpected shape {self.mask.shape}")
        if self.target_raw.shape != (time_count, station_count):
            raise ValueError(f"PM25_raw has unexpected shape {self.target_raw.shape}")
        if self.timestamps.shape != (time_count,):
            raise ValueError(f"timestamps has unexpected shape {self.timestamps.shape}")
        if self.x_features.dtype != np.float32 or self.mask.dtype != np.float32:
            raise TypeError("X_features and M_mask must be float32")
        if not np.isin(self.mask, (0.0, 1.0)).all():
            raise ValueError("M_mask must be binary")
        if not np.array_equal(np.isfinite(self.target_raw), self.mask.astype(bool)):
            raise ValueError("PM25_raw finite entries do not match M_mask")

        if variant == "D" and wind_cone_half_angle is not None:
            self.wind_graphs = wind_features_to_graphs(
                self.x_features,
                _station_coordinates(self.data_dir, station_count),
                half_angle_deg=wind_cone_half_angle,
            )
        elif variant != "F":
            self.wind_graphs = np.load(
                split_dir / "Wind_Graphs.npy"
            )
            if self.wind_graphs.shape != (
                time_count,
                station_count,
                station_count,
            ):
                raise ValueError(
                    f"Wind_Graphs has unexpected shape {self.wind_graphs.shape}"
                )
            if self.wind_graphs.dtype != np.int8:
                raise TypeError("Wind_Graphs must be int8")
        else:
            wind_uv = np.load(split_dir / "Wind_UV.npy")
            if wind_uv.shape != (time_count, station_count, 2):
                raise ValueError(f"Wind_UV has unexpected shape {wind_uv.shape}")
            coordinates = _station_coordinates(self.data_dir, station_count)
            if wind_cone_half_angle is None:
                self.wind_graphs = wind_uv_to_graphs(wind_uv, coordinates)
            else:
                self.wind_graphs = wind_uv_to_graphs(
                    wind_uv,
                    coordinates,
                    half_angle_deg=wind_cone_half_angle,
                )

        final_start = time_count - HISTORY_HOURS - HORIZON_HOURS
        self.starts = np.arange(
            0, final_start + 1, WINDOW_STRIDE, dtype=np.int64
        )
        target_mask = np.asarray(self.mask, dtype=np.float64)
        prefix = np.concatenate(
            (np.zeros((1, station_count)), np.cumsum(target_mask, axis=0)),
            axis=0,
        )
        window_valid_counts = (
            prefix[
                self.starts + HISTORY_HOURS + HORIZON_HOURS
            ]
            - prefix[self.starts + HISTORY_HOURS]
        )
        self.valid_cell_count = int(window_valid_counts.sum())
        same_hour_yesterday = target_mask[:-HISTORY_HOURS] * target_mask[
            HISTORY_HOURS:
        ]
        persistence_prefix = np.concatenate(
            (
                np.zeros((1, station_count)),
                np.cumsum(same_hour_yesterday, axis=0),
            ),
            axis=0,
        )
        self.yesterday_valid_cell_count = int(
            (
                persistence_prefix[self.starts + HISTORY_HOURS]
                - persistence_prefix[self.starts]
            ).sum()
        )
        self.last_observed_valid_cell_count = int(
            (target_mask[self.starts + HISTORY_HOURS - 1] * window_valid_counts).sum()
        )

    def __len__(self) -> int:
        return int(self.starts.size)

    def __getitem__(self, index: int) -> dict[str, Any]:
        start = int(self.starts[index])
        history_end = start + HISTORY_HOURS
        target_end = history_end + HORIZON_HOURS
        x_history = np.array(self.x_features[start:history_end], copy=True)
        graph_history = np.array(self.wind_graphs[start:history_end], copy=True)
        future_meteo = np.array(
            self.x_features[history_end:target_end, :, 1:3], copy=True
        )
        y_target = np.array(
            self.x_features[history_end:target_end, :, 0], copy=True
        )
        y_mask = np.array(self.mask[history_end:target_end], copy=True)
        y_target_raw = np.array(
            self.target_raw[history_end:target_end], copy=True
        )
        y_persistence_raw = np.array(
            self.target_raw[start:history_end], copy=True
        )
        persistence_mask = (
            np.array(self.mask[start:history_end], copy=True)
            * y_mask
        )
        last_history_mask = self.mask[history_end - 1]
        last_observed_raw = np.broadcast_to(
            np.where(
                last_history_mask > 0,
                self.target_raw[history_end - 1],
                np.nan,
            ),
            (HORIZON_HOURS, self.station_count),
        ).copy()
        last_observed_mask = (
            np.broadcast_to(
                self.mask[history_end - 1],
                (HORIZON_HOURS, self.station_count),
            ).copy()
            * y_mask
        )
        target_timestamps = np.array(
            self.timestamps[history_end:target_end], dtype=np.int64, copy=True
        )
        tensors = {
            "X_history": torch.from_numpy(x_history),
            "Wind_Graphs": torch.from_numpy(graph_history),
            "Future_Meteo": torch.from_numpy(future_meteo),
            "Y_target": torch.from_numpy(y_target),
            "Y_mask": torch.from_numpy(y_mask),
            "Y_target_raw": torch.from_numpy(y_target_raw),
            "Y_persistence_raw": torch.from_numpy(y_persistence_raw),
            "Persistence_mask": torch.from_numpy(persistence_mask),
            "Y_last_observed_raw": torch.from_numpy(last_observed_raw),
            "Last_observed_mask": torch.from_numpy(last_observed_mask),
            "target_timestamps": torch.from_numpy(target_timestamps),
        }
        assert tensors["X_history"].shape == (
            24,
            self.station_count,
            self.channel_count,
        )
        assert tensors["Wind_Graphs"].shape == (
            24,
            self.station_count,
            self.station_count,
        )
        assert tensors["Future_Meteo"].shape == (24, self.station_count, 2)
        assert tensors["Y_target"].shape == (24, self.station_count)
        assert tensors["Y_mask"].shape == (24, self.station_count)
        assert tensors["Y_target_raw"].shape == (24, self.station_count)
        assert tensors["Y_persistence_raw"].shape == (24, self.station_count)
        assert tensors["Persistence_mask"].shape == (24, self.station_count)
        assert tensors["Y_last_observed_raw"].shape == (
            24,
            self.station_count,
        )
        assert tensors["Last_observed_mask"].shape == (
            24,
            self.station_count,
        )
        assert tensors["target_timestamps"].shape == (24,)
        return tensors


class ModelInputView(Dataset):
    """Expose the five model inputs required by the existing training loop."""

    def __init__(self, dataset: ContinuousWindowDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        window = self.dataset[index]
        return (
            window["X_history"],
            window["Wind_Graphs"],
            window["Future_Meteo"],
            window["Y_target"],
            window["Y_mask"],
        )
