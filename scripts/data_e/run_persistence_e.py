from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine.metrics_extra import apply_eval_masks, masked_validation_metrics


T_IN = 8
T_OUT = 8
DATASETS = ("knowair_cone90", "knowair_cone45")
BASELINES = ("persistence_t1", "persistence_t24")


def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"{timestamp} {message}", flush=True)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _summary_line(
    dataset: str,
    baseline: str,
    metrics: dict[str, Any],
) -> str:
    horizons = ", ".join(
        f"{name}={float(value):.4f}"
        for name, value in metrics["per_horizon_mae"].items()
    )
    return (
        f"summary dataset={dataset} baseline={baseline} "
        f"MAE={float(metrics['masked_mae']):.4f} "
        f"RMSE={float(metrics['masked_rmse']):.4f} "
        f"R2={float(metrics['overall_r2']):.4f} "
        f"valid_cells={int(metrics['valid_cells'])} "
        f"per_horizon_MAE[{horizons}]"
    )


def _run_dataset(dataset: str, output_root: Path) -> None:
    dataset_dir = PROJECT_ROOT / "data_e" / "built" / dataset
    val_dir = dataset_dir / "val"
    if not val_dir.is_dir():
        val_dir = dataset_dir / "validation"
    metadata = _read_json(dataset_dir / "metadata.json")
    step_hours = int(metadata["step_hours"])
    expected_val_cells = int(metadata["expected_val_cells"])

    sample_starts = np.load(
        val_dir / "sample_start_indices.npy",
        mmap_mode="r",
    )
    pm25_raw = np.load(val_dir / "PM25_raw.npy", mmap_mode="r")
    y_mask = np.load(val_dir / "Y_mask.npy", mmap_mode="r")
    eval_node_mask = np.load(
        dataset_dir / "eval_node_mask.npy",
        mmap_mode="r",
    )
    if sample_starts.ndim != 1 or not np.issubdtype(
        sample_starts.dtype, np.integer
    ):
        raise ValueError("sample_start_indices must be a one-dimensional integer array")
    if pm25_raw.ndim != 2 or y_mask.shape != pm25_raw.shape:
        raise ValueError(
            f"PM25_raw and Y_mask must have matching (T,N) shapes; "
            f"got {pm25_raw.shape} and {y_mask.shape}"
        )
    if eval_node_mask.shape != (pm25_raw.shape[1],):
        raise ValueError(
            f"eval_node_mask must have shape ({pm25_raw.shape[1]},), "
            f"got {eval_node_mask.shape}"
        )
    if sample_starts.size:
        final_start = pm25_raw.shape[0] - T_IN - T_OUT
        if (
            int(sample_starts.min()) < 0
            or int(sample_starts.max()) > final_start
        ):
            raise ValueError("validation sample start falls outside its split")

    _log(f"dataset={dataset} validation_windows={len(sample_starts)}")
    starts = np.asarray(sample_starts, dtype=np.int64)
    target_indices = starts[:, None] + T_IN + np.arange(T_OUT)[None, :]
    persistence24_indices = starts[:, None] + np.arange(T_OUT)[None, :]
    targets = np.asarray(pm25_raw[target_indices])
    target_mask = np.asarray(y_mask[target_indices]) > 0
    valid = apply_eval_masks(
        target_mask,
        np.asarray(eval_node_mask, dtype=bool),
    )

    last_history_values = np.asarray(pm25_raw[starts + T_IN - 1])
    predictions = {
        "persistence_t1": np.broadcast_to(
            last_history_values[:, None, :],
            targets.shape,
        ),
        "persistence_t24": np.asarray(pm25_raw[persistence24_indices]),
    }

    for baseline in BASELINES:
        baseline_started = time.perf_counter()
        metrics = masked_validation_metrics(
            targets,
            predictions[baseline],
            valid,
            step_hours=step_hours,
        )
        actual_val_cells = int(metrics["valid_cells"])
        if actual_val_cells != expected_val_cells:
            raise ValueError(
                f"{dataset}/{baseline}: valid_cells={actual_val_cells}, "
                f"expected {expected_val_cells}"
            )

        output_dir = output_root / dataset / baseline
        output_dir.mkdir(parents=True, exist_ok=False)
        with (output_dir / "metrics.json").open(
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(metrics, handle, indent=2, sort_keys=True, allow_nan=True)
            handle.write("\n")
        elapsed_seconds = time.perf_counter() - baseline_started
        (output_dir / "run_time.json").write_text(
            json.dumps({"seconds": elapsed_seconds}, indent=2) + "\n",
            encoding="utf-8",
        )
        _log(_summary_line(dataset, baseline, metrics))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate raw-unit persistence baselines on KnowAir validation data."
    )
    parser.add_argument(
        "--dataset",
        choices=(*DATASETS, "both"),
        default="both",
    )
    args = parser.parse_args()

    datasets = DATASETS if args.dataset == "both" else (args.dataset,)
    output_root = PROJECT_ROOT / "results_data_e"
    output_dirs = [
        output_root / dataset / baseline
        for dataset in datasets
        for baseline in BASELINES
    ]
    existing = [path for path in output_dirs if path.exists()]
    if existing:
        paths = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"Refusing to overwrite existing output folder(s): {paths}")

    for dataset in datasets:
        _run_dataset(dataset, output_root)


if __name__ == "__main__":
    main()
