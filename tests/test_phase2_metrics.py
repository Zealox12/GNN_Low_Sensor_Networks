import unittest

import numpy as np

from scripts.run_phase2 import (
    forecast_timestamps,
    metric_rows,
    model_config,
    seed_metric_summaries,
)


class Phase2MetricTests(unittest.TestCase):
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
