import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.aggregate_phase3 import (
    KEY_COLUMNS,
    rescore_frame_on_common_mask,
    valid_prediction_keys,
)
from src.engine.phase3_pipeline import (
    LOSS_CURVE_COLUMNS,
    METRIC_COLUMNS,
    _write_phase3_outputs,
)


class Phase3OutputTests(unittest.TestCase):
    def test_writes_validation_curves_and_phase2_format_metrics_without_training(self) -> None:
        history = [
            {
                "epoch": 1,
                "train_loss": 0.4,
                "val_loss": 0.3,
                "learning_rate": 1e-3,
                "train_forecast_loss": 0.4,
                "val_forecast_loss": 0.3,
                "train_weather_loss": 0.0,
                "val_weather_loss": 0.0,
                "weather_mode": "oracle future weather (ERA5 actuals)",
                "gpu_memory_allocated_gb": 0.1,
            },
            {
                "epoch": 2,
                "train_loss": 0.2,
                "val_loss": 0.25,
                "learning_rate": 1e-3,
                "train_forecast_loss": 0.2,
                "val_forecast_loss": 0.25,
                "train_weather_loss": 0.0,
                "val_weather_loss": 0.0,
                "weather_mode": "oracle future weather (ERA5 actuals)",
                "gpu_memory_allocated_gb": 0.1,
            },
        ]
        target = np.arange(1, 241, dtype=np.float64).reshape(2, 24, 5)
        prediction = target + 0.25
        valid = np.ones_like(target, dtype=bool)
        yesterday_valid = valid.copy()
        yesterday_valid[0, 0, 0] = False
        last_observed_valid = valid.copy()
        last_observed_valid[1, 1, 1] = False
        yesterday_prediction = target + 1
        last_observed_prediction = target + 2
        hour_ns = 3_600_000_000_000
        timestamps = (
            np.datetime64("2026-01-01", "ns").astype(np.int64)
            + np.arange(48, dtype=np.int64).reshape(2, 24) * hour_ns
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            loss_csv, loss_png, metrics_csv = _write_phase3_outputs(
                output_dir,
                history,
                2,
                prediction,
                target,
                valid,
                timestamps,
                ["S1", "S2", "S3", "S4", "S5"],
                yesterday_prediction,
                yesterday_valid,
                last_observed_prediction,
                last_observed_valid,
                "D",
                42,
            )

            with loss_csv.open(newline="", encoding="utf-8") as file:
                loss_reader = csv.DictReader(file)
                self.assertEqual(loss_reader.fieldnames, list(LOSS_CURVE_COLUMNS))
                self.assertEqual(len(list(loss_reader)), 2)
            self.assertTrue(loss_png.is_file())

            with metrics_csv.open(newline="", encoding="utf-8") as file:
                metrics_reader = csv.DictReader(file)
                rows = list(metrics_reader)
                self.assertEqual(metrics_reader.fieldnames, list(METRIC_COLUMNS))

            self.assertTrue(rows)
            self.assertEqual({row["split"] for row in rows}, {"validation"})
            self.assertIn(
                ("same_hour_yesterday", "yesterday_observed"),
                {(row["source"], row["subset"]) for row in rows},
            )
            self.assertIn(
                ("last_observed_persistence", "persistence_available"),
                {(row["source"], row["subset"]) for row in rows},
            )
            self.assertIn("month", {row["scope"] for row in rows})
            self.assertFalse(any("test" in path.name.lower() for path in output_dir.iterdir()))


class CommonMaskRescoringTests(unittest.TestCase):
    def test_rescores_only_common_valid_keys_and_checks_dropped_count(self) -> None:
        index = pd.MultiIndex.from_tuples(
            [
                ("2026-05-01T00:00:00Z", "S1", 1),
                ("2026-05-01T01:00:00Z", "S1", 1),
                ("2026-05-01T02:00:00Z", "S1", 1),
            ],
            names=KEY_COLUMNS,
        )
        frame = pd.DataFrame(
            {
                "target_ug_m3": [10.0, 20.0, 30.0],
                "prediction_ug_m3": [11.0, 21.0, 31.0],
                "target_valid": [1, 1, 1],
            },
            index=index,
        )
        common_keys = index[:2]
        reference_targets = frame.loc[common_keys, "target_ug_m3"]

        rescored, dropped = rescore_frame_on_common_mask(
            frame,
            common_keys,
            reference_targets,
            variant="A",
            seed=42,
            expected_cells=2,
            expected_dropped_keys=1,
        )

        self.assertEqual(len(valid_prediction_keys(rescored)), 2)
        self.assertEqual(rescored.index.tolist(), common_keys.tolist())
        self.assertEqual(dropped, 1)

    def test_rejects_unexpected_number_of_dropped_keys(self) -> None:
        index = pd.MultiIndex.from_tuples(
            [
                ("2026-05-01T00:00:00Z", "S1", 1),
                ("2026-05-01T01:00:00Z", "S1", 1),
            ],
            names=KEY_COLUMNS,
        )
        frame = pd.DataFrame(
            {
                "target_ug_m3": [10.0, 20.0],
                "prediction_ug_m3": [11.0, 21.0],
                "target_valid": [1, 1],
            },
            index=index,
        )

        with self.assertRaisesRegex(ValueError, "dropped 1 keys; expected 0"):
            rescore_frame_on_common_mask(
                frame,
                index[:1],
                frame.loc[index[:1], "target_ug_m3"],
                variant="A",
                seed=42,
                expected_cells=1,
                expected_dropped_keys=0,
            )


if __name__ == "__main__":
    unittest.main()
