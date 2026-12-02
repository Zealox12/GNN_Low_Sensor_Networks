import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.engine.handoff_dataset import HandoffDataset


class StaticGraphDatasetTests(unittest.TestCase):
    def test_static_mode_skips_wind_graphs_and_preserves_target_mask(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory)
            train_dir = data_dir / "train"
            train_dir.mkdir()
            with (data_dir / "stations_selected.csv").open(
                "w", newline="", encoding="utf-8"
            ) as file:
                writer = csv.DictWriter(
                    file, fieldnames=("node_id", "station_id", "latitude", "longitude")
                )
                writer.writeheader()
                for index in range(5):
                    writer.writerow(
                        {
                            "node_id": index,
                            "station_id": f"station-{index}",
                            "latitude": 24.9 + index * 0.01,
                            "longitude": 67.0 + index * 0.02,
                        }
                    )

            x_history = np.zeros((1, 24, 5, 7), dtype=np.float32)
            x_history[0, 0, 2, 6] = 1.0
            target = np.zeros((1, 24, 5), dtype=np.float32)
            mask = np.ones_like(target)
            wind_graphs = np.eye(5, dtype=np.int8)[None, None].repeat(24, axis=1)
            np.save(train_dir / "X_history.npy", x_history)
            np.save(train_dir / "Future_Meteo.npy", np.zeros((1, 24, 5, 2), dtype=np.float32))
            np.save(train_dir / "Y_target.npy", target)
            np.save(train_dir / "Y_mask.npy", mask)
            np.save(train_dir / "Wind_Graphs.npy", wind_graphs)

            original_load = np.load

            def reject_dynamic_graph(path: str | Path, *args: object, **kwargs: object):
                if Path(path).name == "Wind_Graphs.npy":
                    raise AssertionError("static mode must not read Wind_Graphs.npy")
                return original_load(path, *args, **kwargs)

            with patch(
                "src.engine.handoff_dataset.np.load",
                side_effect=reject_dynamic_graph,
            ):
                static_dataset = HandoffDataset(
                    data_dir, "train", graph_mode="static"
                )
                x_static, static_graphs, _, _, static_mask = static_dataset[0]

            dynamic_dataset = HandoffDataset(data_dir, "train")
            _, _, _, _, dynamic_mask = dynamic_dataset[0]

            try:
                self.assertFalse(hasattr(static_dataset, "adjacency"))
                self.assertEqual(static_graphs.dtype, torch.float32)
                self.assertTrue(
                    np.array_equal(static_mask.numpy(), dynamic_mask.numpy())
                )
                self.assertEqual(tuple(static_graphs.shape), (24, 5, 5))
                self.assertTrue(
                    torch.equal(
                        static_graphs[0, :, 2],
                        torch.tensor([0, 0, 1, 0, 0], dtype=torch.float32),
                    )
                )
                self.assertEqual(float(static_graphs[0, 2, 2]), 1.0)
                self.assertTrue(torch.all(static_graphs[1] > 0))
                self.assertEqual(float(x_static[0, 2, 6]), 1.0)
            finally:
                for dataset in (static_dataset, dynamic_dataset):
                    for name in ("x", "adjacency", "future_meteo", "y", "mask"):
                        array = getattr(dataset, name, None)
                        if isinstance(array, np.memmap):
                            array._mmap.close()


if __name__ == "__main__":
    unittest.main()
