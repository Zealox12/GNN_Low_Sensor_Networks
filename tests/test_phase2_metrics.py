import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.run_phase2 import (
    evaluate_split,
    forecast_timestamps,
    metric_rows,
    model_config,
    seed_metric_summaries,
)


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
