import unittest

import numpy as np

from scripts.run_phase2 import forecast_timestamps, metric_rows, model_config


class Phase2MetricTests(unittest.TestCase):
    def test_metrics_use_valid_targets_and_pairwise_observed_subset(self) -> None:
        prediction = np.ones((1, 24, 5), dtype=np.float32)
        baseline = np.full((1, 24, 5), 2.0, dtype=np.float32)
        target = np.zeros((1, 24, 5), dtype=np.float32)
        mask = np.ones((1, 24, 5), dtype=np.float32)
        mask[0, 0, 0] = 0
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
        self.assertEqual(model_all["count"], 119)
        self.assertEqual(model_all["mae_ug_m3"], 1.0)
        self.assertEqual(baseline_observed["count"], 118)
        self.assertEqual(baseline_observed["mae_ug_m3"], 2.0)
        self.assertTrue(
            all(
                row["weather_mode"] == "oracle future weather (ERA5 actuals)"
                for row in rows
            )
        )

    def test_ablation_config_changes_only_requested_components(self) -> None:
        config = model_config(False, "no_graph")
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


if __name__ == "__main__":
    unittest.main()
