import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.engine.continuous_dataset import (
    ContinuousWindowDataset,
    compare_d_f_graphs,
    wind_uv_to_graphs,
)


class ContinuousWindowDatasetTests(unittest.TestCase):
    def _write_split(
        self, root: Path, split: str, variant: str, channels: int, length: int
    ) -> None:
        split_dir = root / split
        split_dir.mkdir(parents=True)
        offset = 1000 if split == "validation" else 0
        features = np.zeros((length, 5, channels), dtype=np.float32)
        features[..., 0] = (
            np.arange(length, dtype=np.float32)[:, None] + offset
        )
        mask = np.ones((length, 5), dtype=np.float32)
        mask[30, 0] = 0
        raw = np.broadcast_to(
            np.arange(length, dtype=np.float32)[:, None] + offset, (length, 5)
        ).copy()
        raw[mask == 0] = np.nan
        timestamps = (
            np.arange(length, dtype=np.int64) * 3_600_000_000_000
            + 1_700_000_000_000_000_000
        )
        np.save(split_dir / "X_features.npy", features)
        np.save(split_dir / "M_mask.npy", mask)
        np.save(split_dir / "PM25_raw.npy", raw)
        np.save(split_dir / "timestamps.npy", timestamps)
        if variant == "D":
            graphs = np.broadcast_to(
                np.eye(5, dtype=np.int8), (length, 5, 5)
            ).copy()
            np.save(split_dir / "Wind_Graphs.npy", graphs)
        else:
            np.save(split_dir / "Wind_UV.npy", np.zeros((length, 5, 2), dtype=np.float32))

    def _write_stations(self, root: Path) -> None:
        with (root / "stations_selected.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow(
                ("node_id", "station_id", "latitude", "longitude")
            )
            for index in range(5):
                writer.writerow((index, f"S{index}", 30 + index, -90 + index))

    def test_windows_stay_within_split_and_include_raw_targets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_stations(root)
            self._write_split(root, "train", "D", 7, 60)
            self._write_split(root, "validation", "D", 7, 60)
            dataset = ContinuousWindowDataset(
                root, "D", "validation", channel_count=7
            )
            self.assertEqual(len(dataset), 13)
            self.assertEqual(dataset.valid_cell_count, 13 * 24 * 5 - 7)
            self.assertEqual(dataset.yesterday_valid_cell_count, 13 * 24 * 5 - 13)
            self.assertEqual(dataset.last_observed_valid_cell_count, 13 * 24 * 5 - 31)
            window = dataset[0]
            self.assertEqual(
                set(window),
                {
                    "X_history",
                    "Wind_Graphs",
                    "Future_Meteo",
                    "Y_target",
                    "Y_mask",
                    "Y_target_raw",
                    "Y_persistence_raw",
                    "Persistence_mask",
                    "Y_last_observed_raw",
                    "Last_observed_mask",
                    "target_timestamps",
                },
            )
            self.assertEqual(tuple(window["X_history"].shape), (24, 5, 7))
            self.assertEqual(tuple(window["Future_Meteo"].shape), (24, 5, 2))
            self.assertEqual(tuple(window["Y_target_raw"].shape), (24, 5))
            self.assertEqual(float(window["X_history"][0, 0, 0]), 1000.0)
            self.assertEqual(float(window["Y_target_raw"][0, 0]), 1024.0)
            self.assertEqual(float(window["Y_persistence_raw"][0, 0]), 1000.0)
            self.assertEqual(float(window["Persistence_mask"][0, 0]), 1.0)
            final_history_window = dataset[7]
            self.assertEqual(
                float(final_history_window["Persistence_mask"][23, 0]), 0.0
            )
            self.assertTrue(
                np.isnan(final_history_window["Y_last_observed_raw"][0, 0])
            )
            self.assertEqual(
                float(final_history_window["Last_observed_mask"][0, 0]), 0.0
            )

    def test_f_builds_self_loop_graphs_for_zero_wind(self) -> None:
        coordinates = np.asarray(
            [[30, -90], [31, -90], [30, -89], [31, -89], [32, -90]],
            dtype=np.float64,
        )
        wind_uv = np.zeros((2, 5, 2), dtype=np.float32)
        graphs = wind_uv_to_graphs(wind_uv, coordinates)
        expected = np.broadcast_to(np.eye(5, dtype=np.int8), graphs.shape)
        np.testing.assert_array_equal(graphs, expected)
        result = compare_d_f_graphs(expected, wind_uv, coordinates)
        self.assertEqual(result["identical_fraction"], 1.0)
        self.assertEqual(result["mismatches"], 0)
        self.assertEqual(result["zero_speed_mismatches"], 0)

    def test_f_windows_keep_all_eleven_input_channels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_stations(root)
            self._write_split(root, "validation", "F", 11, 48)
            dataset = ContinuousWindowDataset(
                root, "F", "validation", channel_count=11
            )
            window = dataset[0]
            self.assertEqual(len(dataset), 1)
            self.assertEqual(tuple(window["X_history"].shape), (24, 5, 11))
            self.assertEqual(tuple(window["Wind_Graphs"].shape), (24, 5, 5))

    def test_test_split_is_rejected_before_loading(self) -> None:
        with self.assertRaises(PermissionError):
            ContinuousWindowDataset(
                Path("unread-test-data"), "D", "test", channel_count=7
            )


if __name__ == "__main__":
    unittest.main()
