import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.engine.continuous_dataset import ContinuousWindowDataset
from src.engine.phase3_pipeline import _phase3_seed_output_dir
from src.engine.target_transforms import inverse_transform


class Phase3EStationCountTests(unittest.TestCase):
    def _write_dataset(self, root: Path, station_count: int) -> None:
        split_dir = root / "train"
        split_dir.mkdir(parents=True)
        mask = np.ones((48, station_count), dtype=np.float32)
        features = np.ones((48, station_count, 7), dtype=np.float32)
        raw = np.ones((48, station_count), dtype=np.float32)
        timestamps = np.arange(48, dtype=np.int64)
        graphs = np.broadcast_to(
            np.eye(station_count, dtype=np.int8),
            (48, station_count, station_count),
        ).copy()
        np.save(split_dir / "X_features.npy", features)
        np.save(split_dir / "M_mask.npy", mask)
        np.save(split_dir / "PM25_raw.npy", raw)
        np.save(split_dir / "timestamps.npy", timestamps)
        np.save(split_dir / "Wind_Graphs.npy", graphs)

    def test_continuous_windows_support_both_e_station_counts(self) -> None:
        for variant, station_count in (("E_sparse", 5), ("E_dense", 34)):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                self._write_dataset(root, station_count)
                dataset = ContinuousWindowDataset(
                    root,
                    variant,
                    "train",
                    channel_count=7,
                    station_count=station_count,
                )
                window = dataset[0]
                self.assertEqual(len(dataset), 1)
                self.assertEqual(
                    tuple(window["X_history"].shape), (24, station_count, 7)
                )
                self.assertEqual(
                    tuple(window["Wind_Graphs"].shape),
                    (24, station_count, station_count),
                )
                self.assertEqual(
                    tuple(window["Y_target_raw"].shape), (24, station_count)
                )

    def test_e_outputs_use_isolated_results_root(self) -> None:
        project_root = Path("F:\\workspace")
        self.assertEqual(
            _phase3_seed_output_dir("E_dense", 42, project_root),
            project_root / "results" / "phase3_e" / "E_dense" / "seed_42",
        )
        self.assertEqual(
            _phase3_seed_output_dir("E_sparse", 43, project_root),
            project_root / "results" / "phase3_e" / "E_sparse" / "seed_43",
        )
        self.assertEqual(
            _phase3_seed_output_dir("D", 42, project_root),
            project_root / "results" / "phase3" / "D" / "seed_42",
        )

    def test_e_inverse_transform_uses_unclipped_log_inverse(self) -> None:
        values = np.asarray([-10.0])
        expected = np.expm1(values * 1.0 + 0.0)
        for variant in ("E_dense", "E_sparse"):
            with self.subTest(variant=variant):
                result = inverse_transform(values, variant, mean=0.0, std=1.0)
                np.testing.assert_array_equal(result, expected)


if __name__ == "__main__":
    unittest.main()
