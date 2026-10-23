import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.plot_data_utils import (
    load_sample_times,
    normalize_split,
    resolve_data_dir,
)


class PlotDataUtilsTests(unittest.TestCase):
    def test_validation_alias_loads_variant_timestamp_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            split_dir = Path(temporary_directory) / "validation"
            split_dir.mkdir()
            history = np.array(["2026-05-05T04:00"], dtype="datetime64[ns]").astype(np.int64)
            target = np.array(["2026-05-06T04:00"], dtype="datetime64[ns]").astype(np.int64)
            np.save(split_dir / "timestamps_history_start.npy", history)
            np.save(split_dir / "timestamps_target_start.npy", target)

            self.assertEqual(normalize_split("val"), "validation")
            self.assertEqual(normalize_split("validation"), "validation")
            self.assertEqual(
                load_sample_times(Path(temporary_directory), "val"),
                [{
                    "history_start": "2026-05-05 04:00:00",
                    "target_start": "2026-05-06 04:00:00",
                }],
            )

    def test_variant_data_dir_defaults_to_config_mapping(self) -> None:
        from config import VARIANT_DATA_DIRS

        self.assertEqual(resolve_data_dir("A", None), VARIANT_DATA_DIRS["A"])
        override = Path("custom-variant-data")
        self.assertEqual(resolve_data_dir("C", override), override)


if __name__ == "__main__":
    unittest.main()
