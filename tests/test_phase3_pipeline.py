import unittest

import numpy as np

from src.engine.phase3_pipeline import _metric_report


class Phase3MetricReportTests(unittest.TestCase):
    def test_primary_mask_and_persistence_subset_counts_are_separate(self) -> None:
        target = np.arange(1, 241, dtype=np.float64).reshape(2, 24, 5)
        prediction = target + 1
        valid = np.ones_like(target, dtype=bool)
        valid[0, 0, 0] = False
        yesterday_valid = valid.copy()
        yesterday_valid[0, 0, 1] = False
        last_valid = valid.copy()
        yesterday_prediction = target + 2
        last_prediction = target + 3
        timestamps = np.arange(48, dtype=np.int64).reshape(2, 24)

        report = _metric_report(
            target,
            prediction,
            valid,
            timestamps,
            ["S1", "S2", "S3", "S4", "S5"],
            yesterday_prediction,
            yesterday_valid,
            last_prediction,
            last_valid,
        )

        self.assertEqual(report["valid_cells"], 239)
        self.assertEqual(report["mae"], 1.0)
        baselines = report["baselines"]
        self.assertEqual(baselines["same_hour_yesterday"]["valid_cells"], 238)
        self.assertEqual(
            baselines["model_on_yesterday_observed_subset"]["valid_cells"], 238
        )
        self.assertEqual(
            baselines["last_observed_persistence"]["valid_cells"], 239
        )
        self.assertEqual(
            baselines["model_on_last_observed_subset"]["valid_cells"], 239
        )


if __name__ == "__main__":
    unittest.main()
