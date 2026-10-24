import builtins
import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import (
    evaluate_full_test_comparison,
    make_phase2_figures,
    run_final_test,
)
from scripts.evaluate_baselines import load_split
from scripts.evaluate_model import predict_split
from scripts.plot_data_utils import load_sample_times
from scripts.run_phase2 import evaluate_split, write_predictions
from src.engine.handoff_dataset import HandoffDataset


class TestSplitBlindnessTests(unittest.TestCase):
    def test_development_analysis_never_references_full_raw_source(self) -> None:
        analysis_files = (
            "scripts/run_phase2.py",
            "scripts/evaluate_baselines.py",
            "scripts/evaluate_model.py",
            "scripts/evaluate_full_test_comparison.py",
            "scripts/make_phase2_figures.py",
            "scripts/plot_data_utils.py",
            "scripts/plot_forecast_output.py",
            "scripts/check_device_parity.py",
            "scripts/run_ablations.py",
            "scripts/train_model.py",
            "scripts/predict.py",
            "scripts/walk_forward_validation.py",
        )
        for filename in analysis_files:
            source = (Path(__file__).parents[1] / filename).read_text(
                encoding="utf-8"
            )
            self.assertNotIn("stage1_raw_with_nan.csv", source, filename)
        final_test_source = (
            Path(__file__).parents[1] / "scripts" / "run_final_test.py"
        ).read_text(encoding="utf-8")
        self.assertIn("stage1_raw_with_nan.csv", final_test_source)

    def test_final_test_requires_a_user_locked_config(self) -> None:
        with patch.object(
            run_final_test,
            "LOCKED_CONFIG_PATH",
            Path("missing-user-locked-config.json"),
        ):
            with self.assertRaises(FileNotFoundError):
                run_final_test.load_locked_config()

    def test_development_paths_never_open_test_split_paths(self) -> None:
        def reject_test_path(path: object) -> None:
            parts = {part.lower() for part in Path(str(path)).parts}
            if "test" in parts:
                self.fail(f"Development code attempted to open test path: {path}")

        original_path_open = Path.open
        original_builtin_open = builtins.open
        original_numpy_load = np.load

        def guarded_path_open(path: Path, *args: object, **kwargs: object):
            reject_test_path(path)
            return original_path_open(path, *args, **kwargs)

        def guarded_builtin_open(path: object, *args: object, **kwargs: object):
            reject_test_path(path)
            return original_builtin_open(path, *args, **kwargs)

        def guarded_numpy_load(path: object, *args: object, **kwargs: object):
            reject_test_path(path)
            return original_numpy_load(path, *args, **kwargs)

        with (
            patch.object(Path, "open", guarded_path_open),
            patch.object(builtins, "open", guarded_builtin_open),
            patch.object(np, "load", guarded_numpy_load),
        ):
            data_dir = Path("blind-split-test-data")
            with self.assertRaises(PermissionError):
                HandoffDataset(data_dir, "test")
            with self.assertRaises(PermissionError):
                load_split(data_dir, "test")
            with self.assertRaises(PermissionError):
                evaluate_split(
                    data_dir,
                    "test",
                    "A",
                    0.0,
                    1.0,
                    None,
                    32,
                    torch.device("cpu"),
                )
            with self.assertRaises(PermissionError):
                write_predictions(
                    Path("unused.csv"),
                    "test",
                    data_dir,
                    "A",
                    "oracle future weather (ERA5 actuals)",
                    np.empty((0, 24, 5)),
                    np.empty((0, 24, 5)),
                    np.empty((0, 24, 5)),
                    np.empty((0, 24, 5)),
                    np.empty((0, 24, 5), dtype=bool),
                    "none",
                )
            with self.assertRaises(PermissionError):
                load_sample_times(data_dir, "test")
            with self.assertRaises(PermissionError):
                predict_split(None, "test", 32, torch.device("cpu"))

            with patch("sys.argv", ["evaluate_full_test_comparison.py"]):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit):
                        evaluate_full_test_comparison.main()
            with self.assertRaises(RuntimeError):
                make_phase2_figures.main()


if __name__ == "__main__":
    unittest.main()
