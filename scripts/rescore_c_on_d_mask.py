from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import VARIANT_DATA_DIRS
from src.engine.metrics_extra import metric_values


def _utc_strings(timestamps: np.ndarray) -> list[str]:
    return [
        np.datetime_as_string(np.datetime64(int(value), "ns"), unit="s") + "Z"
        for value in timestamps
    ]


def verify_c_d_mask_metric_identity(seed: int) -> dict[str, object]:
    prediction_path = (
        PROJECT_ROOT
        / "results"
        / "phase2"
        / "C"
        / f"seed_{seed}"
        / "validation_predictions.csv"
    )
    frame = pd.read_csv(prediction_path)
    if set(frame["split"].astype(str)) != {"validation"}:
        raise ValueError(f"non-validation rows found in {prediction_path}")

    data_dir = VARIANT_DATA_DIRS["D"]
    split_dir = data_dir / "validation"
    raw = np.load(split_dir / "PM25_raw.npy", mmap_mode="r")
    mask = np.load(split_dir / "M_mask.npy", mmap_mode="r")
    timestamps = np.load(split_dir / "timestamps.npy", mmap_mode="r")
    stations = pd.read_csv(data_dir / "stations_selected.csv").sort_values("node_id")
    station_ids = stations["station_id"].astype(str).tolist()
    timestamp_labels = _utc_strings(timestamps)
    positions = {
        (timestamp, station_id): (time_index, station_index)
        for time_index, timestamp in enumerate(timestamp_labels)
        for station_index, station_id in enumerate(station_ids)
    }

    target_values = np.empty(len(frame), dtype=np.float64)
    d_valid = np.empty(len(frame), dtype=bool)
    for row_index, row in enumerate(frame.itertuples(index=False)):
        key = (str(row.timestamp_utc), str(row.station_id))
        if key not in positions:
            raise ValueError(f"C validation prediction is outside D validation: {key}")
        time_index, station_index = positions[key]
        target_values[row_index] = float(raw[time_index, station_index])
        d_valid[row_index] = bool(mask[time_index, station_index] > 0)

    c_target = pd.to_numeric(frame["target_ug_m3"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    c_valid = (
        (pd.to_numeric(frame["target_valid"], errors="coerce").to_numpy() == 1)
        & np.isfinite(c_target)
    )
    differing_masks = int(np.count_nonzero(c_valid != d_valid))
    if differing_masks:
        raise AssertionError(
            f"C/D validation masks differ at {differing_masks} prediction cells"
        )
    if not np.allclose(
        c_target[c_valid],
        target_values[c_valid],
        rtol=1e-6,
        atol=1e-4,
    ):
        raise ValueError("C and D raw validation targets disagree on valid cells")
    predictions = pd.to_numeric(
        frame["prediction_ug_m3"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    c_metrics = metric_values(c_target, predictions, c_valid)
    d_mask_metrics = metric_values(c_target, predictions, d_valid)
    metrics_path = prediction_path.with_name("metrics.csv")
    with metrics_path.open(encoding="utf-8", newline="") as file:
        saved_rows = list(csv.DictReader(file))
    saved_c_metrics = next(
        (
            row
            for row in saved_rows
            if row["split"] == "validation"
            and row["source"] == "model"
            and row["subset"] == "all_valid"
            and row["scope"] == "overall"
        ),
        None,
    )
    if saved_c_metrics is None:
        raise ValueError(f"saved C overall metrics are missing from {metrics_path}")
    if int(saved_c_metrics["count"]) != int(c_metrics["n"]):
        raise AssertionError("C prediction count does not match saved C metrics")
    if not np.allclose(
        [c_metrics["mae"], c_metrics["rmse"], c_metrics["r2"]],
        [
            float(saved_c_metrics["mae_ug_m3"]),
            float(saved_c_metrics["rmse_ug_m3"]),
            float(saved_c_metrics["r2"]),
        ],
        rtol=0.0,
        atol=1e-10,
    ):
        raise AssertionError("C prediction metrics do not reproduce saved C metrics")
    if not np.allclose(
        [
            c_metrics["mae"],
            c_metrics["rmse"],
            c_metrics["r2"],
            c_metrics["nmae"],
        ],
        [
            d_mask_metrics["mae"],
            d_mask_metrics["rmse"],
            d_mask_metrics["r2"],
            d_mask_metrics["nmae"],
        ],
        rtol=0.0,
        atol=0.0,
    ):
        raise AssertionError("C metrics did not reproduce under D's identical mask")
    return {
        "seed": seed,
        "c_own_mask_valid_cells": int(c_valid.sum()),
        "d_mask_valid_cells": int(d_valid.sum()),
        "differing_mask_entries": differing_masks,
        "max_c_vs_d_raw_target_abs_difference": float(
            np.max(np.abs(c_target[c_valid] - target_values[c_valid]))
        ),
        "c_own_metrics": c_metrics,
        "d_mask_metrics": d_mask_metrics,
        "saved_c_metrics_match": True,
        "metrics_identical": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Verify that C validation metrics reproduce under D's identical "
            "validation mask."
        )
    )
    parser.add_argument("--seed", type=int, default=42, choices=(42, 43, 44))
    args = parser.parse_args()
    report = verify_c_d_mask_metric_identity(args.seed)
    output_dir = PROJECT_ROOT / "results" / "phase3"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"C_D_mask_identity_seed_{args.seed}.json"
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True))
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
