from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.engine.metrics_extra import (
    metric_values,
    seed_mean_std,
    spatial_r2_rows,
    spatial_r2_summary,
)

SEEDS = (42, 43, 44)
METRIC_NAMES = (
    "mae",
    "rmse",
    "r2",
    "spatial_r2_median_min_3_stations",
    "temporal_r2_station_median",
    "nmae",
)


def _read_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "split" not in frame or set(frame["split"].astype(str)) != {"validation"}:
        raise ValueError(f"{path} contains rows other than validation")
    required = {
        "timestamp_utc",
        "station_id",
        "horizon_step",
        "prediction_ug_m3",
        "target_ug_m3",
        "target_valid",
    }
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} is missing {sorted(required - set(frame.columns))}")
    return frame


def calculate_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    target = pd.to_numeric(frame["target_ug_m3"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    prediction = pd.to_numeric(
        frame["prediction_ug_m3"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    valid = (
        (pd.to_numeric(frame["target_valid"], errors="coerce").to_numpy() == 1)
        & np.isfinite(target)
    )
    overall = metric_values(target, prediction, valid)
    timestamps = frame["timestamp_utc"].astype(str).to_numpy()
    horizon = frame["horizon_step"].to_numpy(dtype=np.int64)
    station_ids = frame["station_id"].astype(str).to_numpy()
    spatial_rows = spatial_r2_rows(
        target,
        prediction,
        valid,
        timestamps,
        horizon,
        station_ids,
        minimum_stations=3,
    )
    candidate_pairs = np.unique(
        np.rec.fromarrays((timestamps[valid], horizon[valid]))
    ).size
    spatial = spatial_r2_summary(spatial_rows, int(candidate_pairs))
    temporal_r2: list[float] = []
    for station_id in sorted(set(station_ids)):
        selected = station_ids == station_id
        score = metric_values(
            target[selected], prediction[selected], valid[selected]
        )["r2"]
        if np.isfinite(score):
            temporal_r2.append(float(score))
    return {
        "valid_cells": int(overall["n"]),
        "mae": float(overall["mae"]),
        "rmse": float(overall["rmse"]),
        "r2": float(overall["r2"]),
        "spatial_r2_median_min_3_stations": float(spatial["median"]),
        "temporal_r2_station_median": (
            float(np.median(temporal_r2)) if temporal_r2 else float("nan")
        ),
        "nmae": float(overall["nmae"]),
    }


def _run_files(variant: str, root: Path) -> list[tuple[int, Path]]:
    return [
        (
            seed,
            root / variant / f"seed_{seed}" / "validation_predictions.csv",
        )
        for seed in SEEDS
        if (root / variant / f"seed_{seed}" / "validation_predictions.csv").is_file()
    ]


def aggregate_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    run_roots = {
        "A": PROJECT_ROOT / "results" / "phase2",
        "B": PROJECT_ROOT / "results" / "phase2",
        "C": PROJECT_ROOT / "results" / "phase2",
        "D": PROJECT_ROOT / "results" / "phase3",
        "F": PROJECT_ROOT / "results" / "phase3",
    }
    for variant, root in run_roots.items():
        for seed, path in _run_files(variant, root):
            metrics = calculate_metrics(_read_predictions(path))
            records.append({"variant": variant, "seed": seed, **metrics})
    return records


def aggregate_metrics(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant in sorted({str(row["variant"]) for row in records}):
        variant_records = [row for row in records if row["variant"] == variant]
        for metric in METRIC_NAMES:
            mean, standard_deviation = seed_mean_std(
                [float(row[metric]) for row in variant_records]
            )
            rows.append(
                {
                    "variant": variant,
                    "metric": metric,
                    "seed_count": int(
                        sum(np.isfinite(float(row[metric])) for row in variant_records)
                    ),
                    "seed_mean": mean,
                    "sample_sd": standard_deviation,
                    "seeds": ",".join(
                        str(row["seed"]) for row in variant_records
                    ),
                }
            )
    return rows


def validate_phase2_mae(records: list[dict[str, Any]]) -> list[str]:
    summary_path = PROJECT_ROOT / "results" / "phase2" / "summary.md"
    summary = summary_path.read_text(encoding="utf-8")
    expected = {
        match.group(1): float(match.group(2))
        for match in re.finditer(
            r"^\|\s*([ABC])\s*\|\s*([0-9]+\.[0-9]+)\s*±",
            summary,
            flags=re.MULTILINE,
        )
    }
    messages: list[str] = []
    for variant in ("A", "B", "C"):
        matching = [row for row in records if row["variant"] == variant]
        seeds = {int(row["seed"]) for row in matching}
        if seeds != set(SEEDS):
            raise RuntimeError(
                f"cannot validate {variant}: expected seeds {SEEDS}, found {sorted(seeds)}"
            )
        mean = float(np.mean([float(row["mae"]) for row in matching]))
        if variant not in expected:
            raise RuntimeError(f"could not find {variant} MAE in {summary_path}")
        if round(mean, 4) != expected[variant]:
            raise AssertionError(
                f"{variant} MAE mean {mean:.8f} does not reproduce "
                f"summary value {expected[variant]:.4f}"
            )
        messages.append(
            f"{variant} MAE mean={mean:.4f} summary={expected[variant]:.4f} "
            "MATCH"
        )
    return messages


def write_aggregation(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("no validation run metrics are available to aggregate")
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "seed_aggregates.csv", index=False)
    lines = [
        "# Validation-only seed aggregation",
        "",
        "Seed means and sample standard deviations across seeds 42, 43, and 44.",
        "All metrics use validation predictions only.",
        "",
        "| Variant | Metric | Seeds | Mean ± sample SD |",
        "|---|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['variant']} | {row['metric']} | {row['seed_count']} | "
            f"{float(row['seed_mean']):.6f} ± {float(row['sample_sd']):.6f} |"
        )
    (output_dir / "seed_aggregates.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate validation metrics across Phase 2 and Phase 3 seeds."
    )
    parser.add_argument(
        "--check-phase2",
        action="store_true",
        help="reproduce A/B/C MAE means from the existing summary without writing output",
    )
    args = parser.parse_args()
    records = aggregate_records()
    if args.check_phase2:
        for message in validate_phase2_mae(records):
            print(message)
        return
    rows = aggregate_metrics(records)
    output_dir = PROJECT_ROOT / "results" / "phase3"
    write_aggregation(output_dir, rows)
    print(f"wrote {output_dir / 'seed_aggregates.csv'}")
    print(f"wrote {output_dir / 'seed_aggregates.md'}")


if __name__ == "__main__":
    main()
