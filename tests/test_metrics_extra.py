import unittest

import numpy as np

from src.engine.metrics_extra import (
    bootstrap_overall,
    bootstrap_spatial_r2,
    metric_values,
    seed_mean_std,
    skill_scores,
    spatial_r2_rows,
    spatial_r2_summary,
)


class ExtraMetricTests(unittest.TestCase):
    def test_metrics_use_masked_targets_and_split_scope_mean(self) -> None:
        target = np.array([1.0, 3.0, 100.0])
        prediction = np.array([2.0, 1.0, 0.0])
        valid = np.array([True, True, False])

        result = metric_values(target, prediction, valid)

        self.assertEqual(result["n"], 2)
        self.assertEqual(result["mae"], 1.5)
        self.assertAlmostEqual(result["rmse"], np.sqrt(2.5))
        self.assertAlmostEqual(result["r2"], 1.0 - 5.0 / 2.0)
        self.assertEqual(result["nmae"], 0.75)

    def test_skill_scores_use_identical_paired_rows(self) -> None:
        result = skill_scores(
            np.array([1.0, 3.0, 5.0]),
            np.array([2.0, 2.0, 999.0]),
            np.array([1.0, 5.0, 4.0]),
            np.array([True, True, False]),
        )

        self.assertEqual(result["n"], 2)
        self.assertAlmostEqual(result["mae_skill"], 0.0)
        self.assertAlmostEqual(result["rmse_skill"], 1.0 - 1.0 / np.sqrt(2.0))

    def test_spatial_r2_thresholds_skip_zero_variance(self) -> None:
        timestamps = np.array(
            ["2026-01-01T00:00Z"] * 5 + ["2026-01-02T00:00Z"] * 4
        )
        steps = np.array([1] * 9)
        stations = np.array(["a", "b", "c", "d", "e"] * 1 + ["a", "b", "c", "d"])
        targets = np.array([1, 2, 3, 4, 5, 1, 1, 1, 1], dtype=float)
        predictions = targets.copy()
        valid = np.ones(9, dtype=bool)
        valid[4] = False

        rows_four = spatial_r2_rows(
            targets, predictions, valid, timestamps, steps, stations, 4
        )
        rows_three = spatial_r2_rows(
            targets, predictions, valid, timestamps, steps, stations, 3
        )

        self.assertEqual(len(rows_four), 1)
        self.assertEqual(rows_four[0]["station_count"], 4)
        self.assertEqual(rows_four[0]["r2"], 1.0)
        self.assertEqual(len(rows_three), 1)
        summary = spatial_r2_summary(rows_four, candidate_pair_count=2)
        self.assertEqual(summary["pairs_used"], 1)
        self.assertEqual(summary["fraction_excluded"], 0.5)

    def test_block_bootstrap_is_reproducible_and_reports_intervals(self) -> None:
        target = np.array([1.0, 3.0, 2.0, 4.0])
        prediction = np.array([2.0, 2.0, 3.0, 3.0])
        baseline = np.array([1.0, 4.0, 2.0, 4.0])
        valid = np.ones(4, dtype=bool)
        timestamps = np.array(
            ["2026-01-01T00:00", "2026-01-01T01:00", "2026-01-02T00:00", "2026-01-02T01:00"],
            dtype="datetime64[m]",
        )

        first = bootstrap_overall(
            target, {"model": prediction}, valid, timestamps,
            {"baseline": baseline}, resamples=100, seed=7,
        )
        second = bootstrap_overall(
            target, {"model": prediction}, valid, timestamps,
            {"baseline": baseline}, resamples=100, seed=7,
        )

        self.assertEqual(first, second)
        self.assertTrue(any(row["metric"] == "mae_skill" for row in first))
        self.assertTrue(
            all(0 < row["resamples"] <= 100 for row in first)
        )

    def test_spatial_bootstrap_resamples_whole_calendar_days(self) -> None:
        rows = [
            {"timestamp": "2026-01-01T00:00:00Z", "r2": 0.2},
            {"timestamp": "2026-01-02T00:00:00Z", "r2": 0.8},
        ]
        candidate_days = np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]")

        first = bootstrap_spatial_r2(
            rows, candidate_days, minimum_stations=4, resamples=100, seed=13
        )
        second = bootstrap_spatial_r2(
            rows, candidate_days, minimum_stations=4, resamples=100, seed=13
        )

        self.assertEqual(first, second)
        self.assertEqual({row["metric"] for row in first}, {"q25", "median", "q75", "fraction_excluded"})
        self.assertTrue(all(row["resamples"] == 100 for row in first))

    def test_seed_standard_deviation_is_sample_standard_deviation(self) -> None:
        mean, deviation = seed_mean_std([2.0, 4.0, float("nan")])
        self.assertEqual(mean, 3.0)
        self.assertAlmostEqual(deviation, np.sqrt(2.0))


if __name__ == "__main__":
    unittest.main()
