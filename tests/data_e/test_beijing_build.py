import unittest

import numpy as np
import pandas as pd

from src.data_e.beijing_build import (
    build_beijing_dynamic_graphs,
    build_variant_arrays,
    inject_burst_outages,
    make_station_subsets,
    pivot_beijing_frame,
)


def _synthetic_beijing_inputs():
    station_count = 34
    stations = pd.DataFrame(
        {
            "node_idx": np.arange(station_count),
            "station_id": [f"station_{i}" for i in range(station_count)],
            "station_key": [
                "beibuxinqu",
                "mentougou",
                "pinggu",
                "tiantan",
                "yungang",
            ]
            + [f"other_{i}" for i in range(station_count - 5)],
            "is_target": [True] * 5 + [False] * (station_count - 5),
            "latitude": 39.0 + np.arange(station_count) * 0.01,
            "longitude": 115.0 + np.arange(station_count) * 0.01,
        }
    )
    split_labels = np.repeat(
        np.array(["train", "validation", "test"]),
        48,
    )
    timestamps = np.arange(split_labels.size).astype("datetime64[h]")
    time_values = np.arange(split_labels.size, dtype=np.float64)[:, None]
    node_values = np.arange(station_count, dtype=np.float64)[None, :]
    dense = 30.0 + time_values * 0.1 + node_values * 0.2
    dense[(np.arange(split_labels.size)[:, None] + node_values.astype(int)) % 17 == 0] = np.nan
    observed = np.isfinite(dense) & (
        (np.arange(split_labels.size)[:, None] + node_values.astype(int)) % 3 != 0
    )
    raw_observed = np.where(observed, dense, np.nan)
    meteo = {
        name: (time_values * (index + 1) * 0.01 + node_values * 0.03)
        for index, name in enumerate(("temp", "press", "rh", "u_wind", "v_wind"))
    }
    values = {
        "pm25_wang_interp": dense,
        "pm25_raw": raw_observed,
        "pm25_observed_mask": observed.astype(np.float64),
        **meteo,
    }
    pivoted = {
        "timestamps": timestamps,
        "split_labels": split_labels,
        "node_indices": np.arange(station_count),
        "values": values,
    }
    stats = {
        "pm25_raw": {"mean": 30.0, "std": 10.0},
        **{
            name: {"mean": 0.0, "std": 1.0}
            for name in ("temp", "press", "rh", "u_wind", "v_wind")
        },
    }
    return stations, pivoted, stats


def _synthetic_split_frame(split_order, *, categorical=False):
    timestamps = pd.date_range(
        "2020-01-01",
        periods=len(split_order),
        freq="h",
        tz="UTC",
    )
    rows = []
    for timestamp, split in zip(timestamps, split_order):
        for node_idx in range(2):
            row = {
                "timestamp_utc": timestamp,
                "node_idx": np.int16(node_idx),
                "split": split,
            }
            row.update(
                {
                    name: float(timestamp.hour + node_idx)
                    for name in (
                        "pm25_wang_interp",
                        "pm25_raw",
                        "pm25_observed_mask",
                        "temp",
                        "press",
                        "rh",
                        "u_wind",
                        "v_wind",
                    )
                }
            )
            rows.append(row)
    frame = pd.DataFrame(rows)
    if categorical:
        frame["split"] = pd.Categorical(
            frame["split"],
            categories=["train", "validation", "test"],
        )
    stations = pd.DataFrame({"node_idx": np.array([0, 1], dtype=np.int16)})
    return frame, stations


class TestBeijingBuild(unittest.TestCase):
    def test_pivot_accepts_ordered_split_blocks(self):
        expected = ["train", "validation", "test"]
        frame, stations = _synthetic_split_frame(expected)

        result = pivot_beijing_frame(frame, stations)

        self.assertEqual(result["split_labels"].tolist(), expected)

    def test_pivot_rejects_validation_and_test_swapped(self):
        frame, stations = _synthetic_split_frame(
            ["train", "test", "validation"]
        )

        with self.assertRaisesRegex(ValueError, "contiguous in time order"):
            pivot_beijing_frame(frame, stations)

    def test_pivot_accepts_ordered_categorical_split_column(self):
        expected = ["train", "validation", "test"]
        frame, stations = _synthetic_split_frame(expected, categorical=True)

        result = pivot_beijing_frame(frame, stations)

        self.assertEqual(result["split_labels"].tolist(), expected)

    def test_subsets_are_nested_and_keep_all_targets(self):
        stations, _, _ = _synthetic_beijing_inputs()

        subsets = make_station_subsets(stations)

        self.assertTrue(set(subsets["N05"]).issubset(subsets["N10"]))
        self.assertTrue(set(subsets["N10"]).issubset(subsets["N17"]))
        self.assertTrue(set(subsets["N17"]).issubset(subsets["N34"]))
        self.assertEqual(len(subsets["N05"]), 5)
        for subset in subsets.values():
            self.assertTrue(set(range(5)).issubset(subset))

    def test_calm_wind_has_no_outgoing_edges_and_eastward_cone_is_directed(self):
        coordinates = np.array(
            [
                [0.0, 0.0],
                [0.0, 1.0],
                [1.0, 0.0],
            ]
        )
        calm = build_beijing_dynamic_graphs(
            coordinates,
            np.zeros((1, 3)),
            np.zeros((1, 3)),
        )
        np.testing.assert_array_equal(calm[0], np.eye(3, dtype=np.uint8))

        eastward = build_beijing_dynamic_graphs(
            coordinates,
            np.ones((1, 3)),
            np.zeros((1, 3)),
        )
        self.assertEqual(eastward[0, 0, 1], 1)
        self.assertEqual(eastward[0, 1, 0], 0)

    def test_burst_changes_only_input_pm25_flag_and_input_mask(self):
        x_features = np.ones((100, 1, 7), dtype=np.float32)
        x_features[..., 0] = 2.0
        m_mask = np.ones((100, 1), dtype=np.float32)
        y_target_z = np.arange(100, dtype=np.float32)[:, None]
        pm25_raw = y_target_z.copy()
        y_masks = {
            "Y_mask": np.ones_like(m_mask),
            "Y_mask_dense": np.ones_like(m_mask),
            "Y_mask_allnodes": np.ones_like(m_mask),
        }
        y_target_before = y_target_z.copy()
        pm25_before = pm25_raw.copy()
        masks_before = {name: value.copy() for name, value in y_masks.items()}
        untouched_channels = x_features[..., 1:6].copy()

        report = inject_burst_outages(
            x_features,
            m_mask,
            np.random.default_rng(42),
        )

        self.assertGreater(report["injected_cells"], 0)
        self.assertAlmostEqual(report["achieved_share"], 0.17)
        self.assertTrue(np.all(x_features[m_mask[:, 0] == 0, 0, 0] == 0.0))
        self.assertTrue(np.all(x_features[m_mask[:, 0] == 0, 0, 6] == 1.0))
        np.testing.assert_array_equal(x_features[..., 1:6], untouched_channels)
        np.testing.assert_array_equal(y_target_z, y_target_before)
        np.testing.assert_array_equal(pm25_raw, pm25_before)
        for name, before in masks_before.items():
            np.testing.assert_array_equal(y_masks[name], before)

        stations, pivoted, stats = _synthetic_beijing_inputs()
        ordinary = build_variant_arrays(
            pivoted,
            stations,
            np.arange(5),
            stats,
            variant_name="beijing_N05",
        )
        burst = build_variant_arrays(
            pivoted,
            stations,
            np.arange(5),
            stats,
            variant_name="beijing_N05_burst",
            burst=True,
        )
        for split_name in ("train", "validation", "test"):
            ordinary_arrays = ordinary["split_data"][split_name]
            burst_arrays = burst["split_data"][split_name]
            for name in (
                "Y_target_z",
                "PM25_raw",
                "Y_mask",
                "Y_mask_dense",
                "Y_mask_allnodes",
            ):
                np.testing.assert_array_equal(
                    burst_arrays[name],
                    ordinary_arrays[name],
                )

    def test_observed_primary_and_dense_secondary_masks_and_counts(self):
        stations, pivoted, stats = _synthetic_beijing_inputs()

        n05 = build_variant_arrays(
            pivoted,
            stations,
            np.arange(5),
            stats,
            variant_name="beijing_N05",
        )
        n34 = build_variant_arrays(
            pivoted,
            stations,
            np.arange(34),
            stats,
            variant_name="beijing_N34",
        )
        validation = n05["split_data"]["validation"]
        observed = pivoted["values"]["pm25_observed_mask"][48:96, :5] == 1
        dense_finite = np.isfinite(
            pivoted["values"]["pm25_wang_interp"][48:96, :5]
        )

        np.testing.assert_array_equal(validation["Y_mask"] > 0, observed)
        np.testing.assert_array_equal(
            validation["Y_mask_dense"] > 0,
            dense_finite,
        )
        np.testing.assert_array_equal(
            validation["Y_mask_allnodes"] > 0,
            observed,
        )
        self.assertEqual(
            n05["metadata"]["expected_val_cells"],
            n34["metadata"]["expected_val_cells"],
        )
        self.assertEqual(
            n05["metadata"]["expected_val_cells_dense"],
            n34["metadata"]["expected_val_cells_dense"],
        )


if __name__ == "__main__":
    unittest.main()
