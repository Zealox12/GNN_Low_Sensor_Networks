from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data_e.dataset_e import WindowedEDataset


class WindowedEDatasetTests(unittest.TestCase):
    def _write_split(self, root: Path, split: str) -> None:
        split_dir = root / split
        split_dir.mkdir(parents=True)
        time_count = 40
        node_count = 6
        features = np.arange(
            time_count * node_count * 18,
            dtype=np.float32,
        ).reshape(time_count, node_count, 18)
        meteo = features[..., 1:].copy()
        raw = features[..., 0].copy() * 2.0 + 5.0
        mask = np.ones((time_count, node_count), dtype=np.float32)
        graphs = np.zeros(
            (time_count, node_count, node_count),
            dtype=np.uint8,
        )
        for time_index in range(time_count):
            graphs[time_index] = np.eye(node_count, dtype=np.uint8)
            graphs[time_index, 0, 1] = time_index % 2
        starts = np.asarray([0, 5, 10, 20], dtype=np.int64)

        np.save(split_dir / "X_features.npy", features)
        np.save(split_dir / "F_meteo.npy", meteo)
        np.save(split_dir / "PM25_raw.npy", raw)
        np.save(split_dir / "M_mask.npy", mask)
        np.save(split_dir / "Y_mask.npy", mask)
        np.save(split_dir / "Wind_Graphs.npy", graphs)
        np.save(split_dir / "sample_start_indices.npy", starts)

    def test_slices_continuous_arrays_into_expected_window(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write_split(root, "train")
            dataset = WindowedEDataset(root, "train")

            x, adjacency, future_meteo, target, mask = dataset[1]
            start = 5
            self.assertEqual(tuple(x.shape), (8, 6, 18))
            self.assertEqual(tuple(adjacency.shape), (8, 6, 6))
            self.assertEqual(tuple(future_meteo.shape), (8, 6, 17))
            self.assertEqual(tuple(target.shape), (8, 6))
            self.assertEqual(tuple(mask.shape), (8, 6))

            expected_features = np.load(root / "train" / "X_features.npy")
            expected_graphs = np.load(root / "train" / "Wind_Graphs.npy")
            np.testing.assert_array_equal(
                target.numpy(),
                expected_features[start + 8:start + 16, :, 0],
            )
            np.testing.assert_array_equal(
                adjacency.numpy(),
                expected_graphs[start:start + 8].astype(np.float32),
            )
            np.testing.assert_array_equal(
                dataset.get_raw_target(1),
                np.load(root / "train" / "PM25_raw.npy")[start + 8:start + 16],
            )

    def test_test_split_requires_explicit_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(PermissionError):
                WindowedEDataset(root, "test")


if __name__ == "__main__":
    unittest.main()
