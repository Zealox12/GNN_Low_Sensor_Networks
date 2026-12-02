import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.aggregate_phase3 import available_e_aggregate_variants
from src.engine.continuous_dataset import ContinuousWindowDataset
from src.engine.phase3_pipeline import (
    _audit_graph_arrays,
    _phase3_metric_rows,
    _phase3_seed_output_dir,
    _write_validation_predictions,
)
from src.engine.target_transforms import inverse_transform
from src.models.wind_gated_stgnn import WindGatedSTGNN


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
            project_root / "results_new" / "phase3_e" / "E_dense" / "seed_42",
        )
        self.assertEqual(
            _phase3_seed_output_dir("E_sparse", 43, project_root),
            project_root / "results_new" / "phase3_e" / "E_sparse" / "seed_43",
        )
        self.assertEqual(
            _phase3_seed_output_dir(
                "E_dense", 42, project_root, ablation="no_graph"
            ),
            project_root
            / "results_new"
            / "phase3_e"
            / "E_dense_nograph"
            / "seed_42",
        )
        self.assertEqual(
            _phase3_seed_output_dir("D", 42, project_root),
            project_root / "results_new" / "phase3" / "D" / "seed_42",
        )

    def test_e_inverse_transform_uses_unclipped_log_inverse(self) -> None:
        values = np.asarray([-10.0])
        expected = np.expm1(values * 1.0 + 0.0)
        for variant in ("E_dense", "E_sparse"):
            with self.subTest(variant=variant):
                result = inverse_transform(values, variant, mean=0.0, std=1.0)
                np.testing.assert_array_equal(result, expected)

    def test_no_graph_model_uses_feature_width_for_both_station_counts(self) -> None:
        for station_count in (5, 34):
            with self.subTest(station_count=station_count):
                model = WindGatedSTGNN(
                    in_features=7,
                    gat_hidden=4,
                    gat_out=4,
                    lstm_hidden=4,
                    gru_hidden=8,
                    use_graph=False,
                )
                self.assertIsNone(model.spatial)
                self.assertEqual(model.temporal.encoder.input_size, 7)
                history = torch.zeros(1, 24, station_count, 7)
                graphs = torch.eye(station_count, dtype=torch.int8).expand(
                    1, 24, station_count, station_count
                )
                future_meteo = torch.zeros(1, 24, station_count, 2)
                with torch.no_grad():
                    prediction = model(history, graphs, future_meteo)
                self.assertEqual(
                    tuple(prediction.shape), (1, 24, station_count)
                )

    def test_e_graph_audit_breaks_out_zero_speed_mismatches(self) -> None:
        graphs = np.asarray(
            (
                ((1, 1), (0, 1)),
                ((1, 0), (0, 1)),
            ),
            dtype=np.int8,
        )
        wind_uv = np.zeros((2, 2, 2), dtype=np.float32)
        rebuilt = np.broadcast_to(
            np.eye(2, dtype=np.int8), graphs.shape
        ).copy()
        audit = _audit_graph_arrays(graphs, wind_uv, rebuilt)
        self.assertEqual(audit["entries"], 8)
        self.assertEqual(audit["mismatches"], 1)
        self.assertEqual(audit["zero_speed_mismatches"], 1)
        self.assertEqual(audit["nonzero_speed_mismatches"], 0)
        self.assertAlmostEqual(
            audit["mean_incoming_edges_per_station_hour"], 1.25
        )
        self.assertEqual(audit["hours_with_no_off_diagonal_edges"], 1)
        self.assertEqual(
            audit["fraction_hours_with_no_off_diagonal_edges"], 0.5
        )

    def test_phase3_metric_rows_and_predictions_record_no_graph(self) -> None:
        target = np.arange(1, 73, dtype=np.float64).reshape(1, 24, 3)
        prediction = target + 1
        valid = np.ones_like(target, dtype=bool)
        yesterday = target - 1
        last_observed = target - 2
        timestamps = (
            np.datetime64("2026-01-01", "ns").astype(np.int64)
            + np.arange(24, dtype=np.int64)[None, :] * 3_600_000_000_000
        )
        station_ids = ["S1", "S2", "S3"]
        rows = _phase3_metric_rows(
            prediction,
            target,
            valid,
            timestamps,
            station_ids,
            yesterday,
            valid,
            last_observed,
            valid,
            "E_sparse",
            "no_graph",
        )
        self.assertEqual({row["ablation"] for row in rows}, {"no_graph"})

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "validation_predictions.csv"
            _write_validation_predictions(
                path,
                prediction,
                target,
                valid,
                timestamps,
                station_ids,
                yesterday,
                valid,
                last_observed,
                valid,
                "E_sparse",
                "no_graph",
            )
            frame = pd.read_csv(path)
            self.assertEqual(set(frame["ablation"]), {"no_graph"})
            self.assertEqual(set(frame["split"]), {"validation"})

    def test_aggregate_discovers_no_graph_only_when_direct_seed_files_exist(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            nested_smoke = (
                root
                / "E_dense_nograph"
                / "seed_42"
                / "smoke_cpu"
                / "validation_predictions.csv"
            )
            nested_smoke.parent.mkdir(parents=True)
            nested_smoke.touch()
            self.assertEqual(
                available_e_aggregate_variants(root),
                ["E_dense", "E_sparse"],
            )

            main_prediction = (
                root
                / "E_dense_nograph"
                / "seed_42"
                / "validation_predictions.csv"
            )
            main_prediction.touch()
            self.assertEqual(
                available_e_aggregate_variants(root),
                ["E_dense", "E_sparse", "E_dense_nograph"],
            )


if __name__ == "__main__":
    unittest.main()
