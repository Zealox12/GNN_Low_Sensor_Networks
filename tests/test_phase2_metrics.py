import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.run_phase2 import (
    _load_phase2_data_settings,
    evaluate_split,
    forecast_timestamps,
    metric_rows,
    model_config,
    seed_metric_summaries,
)
from src.engine.metrics_extra import invert_target


class _EvaluationDataset(torch.utils.data.Dataset):
    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        return (
            torch.zeros((24, 5, 7)),
            torch.eye(5, dtype=torch.int8).expand(24, 5, 5).contiguous(),
            torch.zeros((24, 5, 2)),
            torch.zeros((24, 5)),
            torch.ones((24, 5)),
        )


class _ZeroPredictionModel:
    use_weather_lstm = False

    def eval(self) -> None:
        return None

    def __call__(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        future_meteo: torch.Tensor,
    ) -> torch.Tensor:
        return torch.zeros((x.shape[0], 24, 5))


class Phase2MetricTests(unittest.TestCase):
    def test_variant_legacy_target_transforms_and_optional_scaler_file(self) -> None:
        expected = {
            "A": ("zscore", 10.0, 2.0),
            "B": ("log1p_zscore", 11.0, 3.0),
            "C": ("log1p_zscore", 12.0, 4.0),
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for variant, (target_transform, mean, std) in expected.items():
                with self.subTest(variant=variant):
                    data_dir = root / f"data_{variant}"
                    data_dir.mkdir()
                    (data_dir / "metadata.json").write_text(
                        json.dumps(
                            {
                                "variant": variant,
                                "pm25": {
                                    "transform": {"mean": mean, "std": std}
                                },
                            }
                        ),
                        encoding="utf-8",
                    )
                    (
                        metadata,
                        metadata_path,
                        loaded_variant,
                        loaded_mean,
                        loaded_std,
                        loaded_transform,
                    ) = _load_phase2_data_settings(data_dir, variant)
                    self.assertTrue(metadata)
                    self.assertIsNotNone(metadata_path)
                    self.assertEqual(loaded_variant, variant)
                    self.assertEqual(loaded_mean, mean)
                    self.assertEqual(loaded_std, std)
                    self.assertEqual(loaded_transform, target_transform)
                    if variant == "A":
                        np.testing.assert_array_equal(
                            invert_target(
                                np.array([2.0]), 0.0, 1.0, loaded_transform
                            ),
                            np.array([2.0]),
                        )

    def test_scaler_stats_override_legacy_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory) / "data_A_baseline"
            data_dir.mkdir()
            (data_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "variant": "A",
                        "pm25": {
                            "transform": {"mean": 3.0, "std": 2.0}
                        },
                    }
                ),
                encoding="utf-8",
            )
            (data_dir / "scaler_stats.json").write_text(
                json.dumps(
                    {
                        "variant": "A",
                        "target_transform": "zscore",
                        "mean": 8.0,
                        "std": 5.0,
                    }
                ),
                encoding="utf-8",
            )
            (
                metadata,
                metadata_path,
                variant,
                mean,
                std,
                target_transform,
            ) = _load_phase2_data_settings(data_dir, "A")
        self.assertTrue(metadata)
        self.assertIsNotNone(metadata_path)
        self.assertEqual(variant, "A")
        self.assertEqual((mean, std), (8.0, 5.0))
        self.assertEqual(target_transform, "zscore")

    def test_variant_c_uses_metadata_training_transform_stats(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory) / "data_C_clipped_log_transform"
            data_dir.mkdir()
            (data_dir / "metadata.json").write_text(
                json.dumps(
                    {
                        "variant": "C",
                        "pm25": {
                            "transform": {"mean": 3.75, "std": 0.95}
                        },
                    }
                ),
                encoding="utf-8",
            )
            (data_dir / "scaler_stats.json").write_text(
                json.dumps(
                    {
                        "variant": "C",
                        "target_transform": "zscore",
                        "mean": 51.0,
                        "std": 49.0,
                    }
                ),
                encoding="utf-8",
            )
            (
                _,
                _,
                variant,
                mean,
                std,
                target_transform,
            ) = _load_phase2_data_settings(data_dir, "C")
        self.assertEqual(variant, "C")
        self.assertEqual((mean, std), (3.75, 0.95))
        self.assertEqual(target_transform, "log1p_zscore")
        restored = invert_target(np.array([-5.0]), mean, std, target_transform)
        np.testing.assert_allclose(restored, np.expm1(-1.0))

    def test_scaler_stats_can_supply_stats_without_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_dir = Path(temporary_directory) / "data_A_baseline"
            data_dir.mkdir()
            (data_dir / "scaler_stats.json").write_text(
                json.dumps(
                    {
                        "variant": "A",
                        "target_transform": "zscore",
                        "mean": 8.0,
                        "std": 5.0,
                    }
                ),
                encoding="utf-8",
            )
            (
                metadata,
                metadata_path,
                variant,
                mean,
                std,
                target_transform,
            ) = _load_phase2_data_settings(data_dir, "A")
        self.assertEqual(metadata, {})
        self.assertIsNone(metadata_path)
        self.assertEqual(variant, "A")
        self.assertEqual((mean, std), (8.0, 5.0))
        self.assertEqual(target_transform, "zscore")

    def test_isolated_regression_can_skip_missing_raw_baseline_extract(self) -> None:
        raw_targets = np.zeros((1, 24, 5), dtype=np.float32)
        timestamps = np.array([1_700_000_000_000_000_000], dtype=np.int64)

        def load_array(path: str | Path, **kwargs: object) -> np.ndarray:
            if Path(path).name == "Y_target_raw.npy":
                return raw_targets
            if Path(path).name == "timestamps_target_start.npy":
                return timestamps
            raise AssertionError(f"unexpected array read: {path}")

        with (
            patch(
                "scripts.run_phase2.HandoffDataset",
                return_value=_EvaluationDataset(),
            ),
            patch(
                "scripts.run_phase2.raw_observation_baselines",
                side_effect=AssertionError("raw baseline file must not be read"),
            ),
            patch("scripts.run_phase2.np.load", side_effect=load_array),
        ):
            result = evaluate_split(
                Path("isolated-regression"),
                "validation",
                "A",
                0.0,
                1.0,
                _ZeroPredictionModel(),
                32,
                torch.device("cpu"),
                include_raw_baselines=False,
            )
        self.assertTrue(np.isnan(result[3]).all())
        self.assertFalse(result[4].any())
        self.assertTrue(np.isnan(result[5]).all())

    def test_metrics_use_valid_targets_and_pairwise_observed_subset(self) -> None:
        prediction = np.ones((1, 24, 5), dtype=np.float32)
        baseline = np.full((1, 24, 5), 2.0, dtype=np.float32)
        target = np.zeros((1, 24, 5), dtype=np.float32)
        mask = np.ones((1, 24, 5), dtype=np.float32)
        mask[0, 0, 0] = 0
        persistence = np.full((1, 24, 5), 3.0, dtype=np.float32)
        persistence[0, 2, 2] = np.nan
        yesterday_observed = np.ones((1, 24, 5), dtype=bool)
        yesterday_observed[0, 1, 1] = False

        rows = metric_rows(
            "validation",
            "A",
            "oracle future weather (ERA5 actuals)",
            prediction,
            baseline,
            target,
            mask,
            yesterday_observed,
            ["station-1", "station-2", "station-3", "station-4", "station-5"],
            "none",
            persistence,
        )
        model_all = next(
            row
            for row in rows
            if row["source"] == "model"
            and row["subset"] == "all_valid"
            and row["scope"] == "overall"
        )
        baseline_observed = next(
            row
            for row in rows
            if row["source"] == "same_hour_yesterday"
            and row["subset"] == "yesterday_observed"
            and row["scope"] == "overall"
        )
        model_persistence = next(
            row
            for row in rows
            if row["source"] == "model"
            and row["subset"] == "persistence_available"
            and row["scope"] == "overall"
        )
        persistence_baseline = next(
            row
            for row in rows
            if row["source"] == "last_observed_persistence"
            and row["subset"] == "persistence_available"
            and row["scope"] == "overall"
        )
        self.assertEqual(model_all["count"], 119)
        self.assertEqual(model_all["mae_ug_m3"], 1.0)
        self.assertEqual(baseline_observed["count"], 118)
        self.assertEqual(baseline_observed["mae_ug_m3"], 2.0)
        self.assertEqual(model_persistence["count"], 118)
        self.assertEqual(persistence_baseline["count"], 118)
        self.assertTrue(
            all(
                row["weather_mode"] == "oracle future weather (ERA5 actuals)"
                for row in rows
            )
        )

    def test_ablation_config_changes_only_requested_components(self) -> None:
        config = model_config(False, "no_graph")
        self.assertEqual(model_config(False)["in_features"], 7)
        self.assertEqual(
            model_config(False, input_channels=11)["in_features"], 11
        )
        self.assertFalse(config["use_graph"])
        self.assertTrue(config["use_attention"])
        self.assertTrue(config["use_future_meteo"])
        self.assertFalse(config["use_weather_lstm"])

    def test_forecast_timestamps_are_iso_utc_strings(self) -> None:
        starts = np.array(
            ["2026-07-01T00:00:00"], dtype="datetime64[ns]"
        ).astype(np.int64)
        timestamps = forecast_timestamps(starts, 2)
        self.assertEqual(
            timestamps.tolist(),
            [["2026-07-01T00:00:00Z", "2026-07-01T01:00:00Z"]],
        )

    def test_seed_metric_summaries_report_mean_and_sample_standard_deviation(self) -> None:
        rows = []
        for mae, seed, count in ((2.0, "42", 100), (4.0, "43", 120)):
            rows.append(
                {
                    "variant": "A",
                    "ablation": "none",
                    "weather_mode": "oracle future weather (ERA5 actuals)",
                    "split": "validation",
                    "source": "model",
                    "subset": "all_valid",
                    "scope": "overall",
                    "station_id": "",
                    "horizon_step": "",
                    "month": "",
                    "count": str(count),
                    "mae_ug_m3": str(mae),
                    "rmse_ug_m3": str(mae + 1),
                    "r2": str(0.5),
                    "seed": seed,
                }
            )
        summary = seed_metric_summaries([({}, [rows[0]]), ({}, [rows[1]])])[0]
        self.assertEqual(summary["seed_count"], 2)
        self.assertEqual(summary["count_mean"], 110.0)
        self.assertEqual(summary["mae_mean"], 3.0)
        self.assertAlmostEqual(summary["mae_std"], np.sqrt(2.0))


if __name__ == "__main__":
    unittest.main()
