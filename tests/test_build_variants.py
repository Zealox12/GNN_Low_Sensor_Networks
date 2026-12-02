import unittest

import numpy as np
import pandas as pd

from scripts.build_variants import (
    causal_forward_fill,
    fit_variant_statistics,
    reconstruct_wind_graphs,
    transform_target,
    verify_c_clip_difference,
    _metadata_for_variant,
)


class BuildVariantsTests(unittest.TestCase):
    def test_wind_cone_angles_preserve_default_and_nest_edges(self) -> None:
        coordinates = np.array(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
            ],
            dtype=np.float64,
        )
        direction_from = np.array([[270.0, 270.0, 270.0]])
        default_graphs = reconstruct_wind_graphs(
            coordinates,
            direction_from,
        )
        cone45 = reconstruct_wind_graphs(
            coordinates,
            direction_from,
            half_angle_deg=45.0,
        )
        cone90 = reconstruct_wind_graphs(
            coordinates,
            direction_from,
            half_angle_deg=90.0,
        )
        cone135 = reconstruct_wind_graphs(
            coordinates,
            direction_from,
            half_angle_deg=135.0,
        )

        np.testing.assert_array_equal(cone45, default_graphs)
        self.assertTrue(np.all(~cone45.astype(bool) | cone90.astype(bool)))
        self.assertTrue(np.all(~cone90.astype(bool) | cone135.astype(bool)))

    def test_statistics_ignore_rows_after_training_cutoff(self) -> None:
        frame = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    [
                        "2025-01-01T00:00:00",
                        "2025-01-01T01:00:00",
                        "2025-01-01T02:00:00",
                        "2025-01-01T03:00:00",
                    ]
                ),
                "pm25": [1.0, 3.0, 10000.0, 20000.0],
                "temperature_2m": [10.0, 14.0, 1000.0, 2000.0],
                "relative_humidity_2m": [20.0, 40.0, 1000.0, 2000.0],
                "wind_speed": [2.0, 6.0, 1000.0, 2000.0],
            }
        )
        cutoff = pd.Timestamp("2025-01-01T02:00:00")
        expected_by_variant = {
            variant: fit_variant_statistics(frame, variant, cutoff)
            for variant in ("A", "B", "C")
        }
        changed = frame.copy()
        changed.loc[2:, ["pm25", "temperature_2m", "relative_humidity_2m", "wind_speed"]] *= 100
        for variant, expected in expected_by_variant.items():
            actual = fit_variant_statistics(changed, variant, cutoff)
            self.assertEqual(actual, expected)

    def test_forward_fill_is_causal_and_respects_six_hour_limit(self) -> None:
        values = np.array(
            [np.nan, 10.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 99.0],
            dtype=np.float32,
        ).reshape(10, 1, 1)
        filled, missing, unfillable = causal_forward_fill(values, max_gap_hours=6)
        self.assertTrue(unfillable[0, 0, 0])
        self.assertTrue(np.all(filled[2:8, 0, 0] == 10.0))
        self.assertTrue(unfillable[8, 0, 0])
        self.assertEqual(float(filled[8, 0, 0]), 0.0)
        self.assertFalse(missing[1, 0, 0])

        changed_future = values.copy()
        changed_future[9, 0, 0] = 99999.0
        changed_filled, _, _ = causal_forward_fill(changed_future, max_gap_hours=6)
        np.testing.assert_array_equal(filled[:9], changed_filled[:9])

    def test_variant_target_formulas_and_c_variant_split_rule(self) -> None:
        stats = {"pm25": {"mean": 1.0, "std": 2.0, "clip_upper": 5.0}}
        raw = np.array([0.0, 5.0, 10.0, np.nan], dtype=np.float32)
        expected_a = np.array([-0.5, 2.0, 4.5, np.nan], dtype=np.float32)
        expected_b = np.array(
            [(np.log1p(0.0) - 1.0) / 2.0, (np.log1p(5.0) - 1.0) / 2.0,
             (np.log1p(10.0) - 1.0) / 2.0, np.nan],
            dtype=np.float32,
        )
        expected_c_train = np.array(
            [(np.log1p(0.0) - 1.0) / 2.0, (np.log1p(5.0) - 1.0) / 2.0,
             (np.log1p(5.0) - 1.0) / 2.0, np.nan],
            dtype=np.float32,
        )

        np.testing.assert_allclose(transform_target(raw, "A", stats, "train"), expected_a, equal_nan=True)
        np.testing.assert_allclose(transform_target(raw, "B", stats, "train"), expected_b, equal_nan=True)
        np.testing.assert_allclose(
            transform_target(raw, "C", stats, "train"), expected_c_train, equal_nan=True
        )
        np.testing.assert_allclose(
            transform_target(raw, "C", stats, "validation"), expected_b, equal_nan=True
        )

    def test_c_clip_refit_only_changes_values_above_new_threshold(self) -> None:
        raw = np.array([100.0, 196.4, 196.5, 230.0])
        old = np.minimum(raw, 196.844578)
        new = np.minimum(raw, 196.4)
        result = verify_c_clip_difference(
            old, new, raw, np.ones(raw.shape, dtype=bool), 196.844578, 196.4
        )
        self.assertEqual(result["differing_observed_positions"], 2)
        self.assertLessEqual(
            result["maximum_difference_ug_m3"],
            result["maximum_allowed_difference_ug_m3"],
        )

    def test_c_metadata_documents_clip_fit_and_validation_target_space(self) -> None:
        original = {
            "pm25": {
                "transform": {
                    "variant": "C",
                    "transform": "log1p",
                    "clip_upper": 200.0,
                    "q1": 20.0,
                    "q3": 65.0,
                    "iqr": 45.0,
                    "mean": 3.5,
                    "std": 0.8,
                }
            }
        }
        statistics = {
            "pm25": {
                "transform": "clip_then_log1p",
                "clip_upper": 190.0,
                "q1": 25.0,
                "q3": 66.0,
                "iqr": 41.0,
                "mean": 3.6,
                "std": 0.7,
                "observed_count": 100,
            },
            "temperature_2m": {"mean": 20.0, "std": 2.0, "observed_count": 100},
            "relative_humidity_2m": {"mean": 50.0, "std": 5.0, "observed_count": 100},
            "wind_speed": {"mean": 4.0, "std": 1.0, "observed_count": 100},
        }
        metadata = _metadata_for_variant(
            original,
            "C",
            statistics,
            {"end_exclusive": "2025-02-01T00:00:00"},
            {},
            {},
        )
        self.assertEqual(metadata["clip_threshold_comparison"]["old"]["clip_upper"], 200.0)
        self.assertEqual(metadata["clip_threshold_comparison"]["new"]["clip_upper"], 190.0)
        self.assertTrue(metadata["clip_threshold_comparison"]["applied_to_training_pm25_targets"])
        self.assertIn(
            "un-clipped log1p validation", metadata["early_stopping_validation_loss"]
        )


if __name__ == "__main__":
    unittest.main()
