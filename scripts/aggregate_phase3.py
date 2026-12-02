from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import RESULTS_DIR
from src.engine.metrics_extra import (
    metric_values,
    seed_mean_std,
    spatial_r2_rows,
    spatial_r2_summary,
)

SEEDS = (42, 43, 44)
VARIANTS = ("A", "B", "C", "D", "F")
METRIC_NAMES = (
    "mae",
    "rmse",
    "r2",
    "spatial_r2_median_min_3_stations",
    "temporal_r2_station_median",
    "nmae",
)
KEY_COLUMNS = ("timestamp_utc", "station_id", "horizon_step")
COMMON_MASK_CELL_COUNT = 159_075
ABC_DROPPED_KEY_COUNT = 2_760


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


def _read_indexed_predictions(path: Path, variant: str) -> pd.DataFrame:
    frame = _read_predictions(path)
    if "variant" not in frame or set(frame["variant"].astype(str)) != {variant}:
        raise ValueError(f"{path} does not contain only variant {variant}")
    frame["timestamp_utc"] = frame["timestamp_utc"].astype(str)
    frame["station_id"] = frame["station_id"].astype(str)
    frame["horizon_step"] = pd.to_numeric(
        frame["horizon_step"], errors="raise"
    ).astype(np.int64)
    frame = frame.set_index(list(KEY_COLUMNS)).sort_index()
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate validation prediction keys in {path}")
    return frame


def valid_prediction_keys(frame: pd.DataFrame) -> pd.MultiIndex:
    target = pd.to_numeric(frame["target_ug_m3"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    target_valid = (
        pd.to_numeric(frame["target_valid"], errors="coerce").to_numpy() == 1
    )
    return frame.index[target_valid & np.isfinite(target)]


def rescore_frame_on_common_mask(
    frame: pd.DataFrame,
    common_keys: pd.MultiIndex,
    reference_targets: pd.Series,
    *,
    variant: str,
    seed: int,
    expected_cells: int = COMMON_MASK_CELL_COUNT,
    expected_dropped_keys: int | None = None,
) -> tuple[pd.DataFrame, int]:
    valid_keys = valid_prediction_keys(frame)
    missing_keys = common_keys.difference(valid_keys)
    if len(missing_keys):
        raise ValueError(
            f"{variant} seed {seed} is missing {len(missing_keys)} common-mask keys"
        )
    dropped_keys = len(valid_keys.difference(common_keys))
    if len(common_keys) != expected_cells:
        raise ValueError(
            f"Common mask has {len(common_keys)} keys; expected {expected_cells}"
        )
    if (
        expected_dropped_keys is not None
        and dropped_keys != expected_dropped_keys
    ):
        raise ValueError(
            f"{variant} seed {seed} dropped {dropped_keys} keys; "
            f"expected {expected_dropped_keys}"
        )

    rescored = frame.loc[common_keys].copy()
    rescored_valid = valid_prediction_keys(rescored)
    if not rescored.index.equals(rescored_valid):
        raise ValueError(f"{variant} seed {seed} is not valid on every common key")
    target = pd.to_numeric(
        rescored["target_ug_m3"], errors="coerce"
    ).astype(np.float64)
    reference = pd.to_numeric(
        reference_targets.reindex(common_keys), errors="coerce"
    ).astype(np.float64)
    if not np.allclose(
        target.to_numpy(),
        reference.to_numpy(),
        rtol=0.0,
        atol=1e-4,
    ):
        raise ValueError(
            f"{variant} seed {seed} target values differ on the common mask"
        )
    return rescored, dropped_keys


def iter_common_mask_runs(
    *,
    verbose: bool = True,
) -> Iterator[tuple[str, int, pd.DataFrame, pd.DataFrame, int]]:
    """Yield original and common-mask validation frames, enforcing mask parity."""
    roots = {
        "A": PROJECT_ROOT / "results" / "phase2",
        "B": PROJECT_ROOT / "results" / "phase2",
        "C": PROJECT_ROOT / "results" / "phase2",
        "D": PROJECT_ROOT / "results" / "phase3",
        "F": PROJECT_ROOT / "results" / "phase3",
    }
    reference_path = roots["D"] / "D" / "seed_42" / "validation_predictions.csv"
    reference_frame = _read_indexed_predictions(reference_path, "D")
    common_keys = valid_prediction_keys(reference_frame)
    if len(common_keys) != COMMON_MASK_CELL_COUNT:
        raise ValueError(
            f"D seed 42 has {len(common_keys)} valid keys; "
            f"expected {COMMON_MASK_CELL_COUNT}"
        )
    reference_targets = pd.to_numeric(
        reference_frame.loc[common_keys, "target_ug_m3"], errors="coerce"
    ).astype(np.float64)
    reference_mask = common_keys
    variant_masks: dict[str, pd.MultiIndex] = {}

    for variant in VARIANTS:
        for seed in SEEDS:
            path = roots[variant] / variant / f"seed_{seed}" / "validation_predictions.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing validation predictions: {path}")
            frame = (
                reference_frame
                if variant == "D" and seed == 42
                else _read_indexed_predictions(path, variant)
            )
            if not frame.index.equals(reference_frame.index):
                raise ValueError(
                    f"Validation prediction keys differ for {variant} seed {seed}"
                )
            valid_keys = valid_prediction_keys(frame)
            if variant not in variant_masks:
                variant_masks[variant] = valid_keys
            elif not valid_keys.equals(variant_masks[variant]):
                raise ValueError(
                    f"Validation masks differ between {variant} seeds"
                )
            if variant in ("D", "F") and not valid_keys.equals(reference_mask):
                raise ValueError(
                    f"D/F validation mask differs for {variant} seed {seed}"
                )

            expected_dropped = (
                ABC_DROPPED_KEY_COUNT if variant in ("A", "B", "C") else 0
            )
            rescored, dropped_keys = rescore_frame_on_common_mask(
                frame,
                common_keys,
                reference_targets,
                variant=variant,
                seed=seed,
                expected_dropped_keys=expected_dropped,
            )
            cell_count = len(valid_prediction_keys(rescored))
            if cell_count != COMMON_MASK_CELL_COUNT:
                raise ValueError(
                    f"{variant} seed {seed} has {cell_count} common-mask cells; "
                    f"expected {COMMON_MASK_CELL_COUNT}"
                )
            if verbose:
                print(
                    f"common_mask variant={variant} seed={seed} "
                    f"cells={cell_count} keys_dropped={dropped_keys}"
                )
            yield variant, seed, frame, rescored, dropped_keys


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


def available_e_aggregate_variants(results_root: Path) -> list[str]:
    variants = ["E_dense", "E_sparse"]
    for base_variant in ("E_dense", "E_sparse"):
        no_graph_variant = f"{base_variant}_nograph"
        if any(
            (
                results_root
                / no_graph_variant
                / f"seed_{seed}"
                / "validation_predictions.csv"
            ).is_file()
            for seed in SEEDS
        ):
            variants.append(no_graph_variant)
    return variants


def aggregate_e_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    root = PROJECT_ROOT / "results" / "phase3_e"
    for variant in available_e_aggregate_variants(root):
        source_variant = (
            variant[: -len("_nograph")]
            if variant.endswith("_nograph")
            else variant
        )
        expected_ablation = "no_graph" if variant.endswith("_nograph") else "none"
        for seed in SEEDS:
            path = root / variant / f"seed_{seed}" / "validation_predictions.csv"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing validation predictions for {variant} seed {seed}: {path}"
                )
            frame = _read_predictions(path)
            if "variant" not in frame or set(
                frame["variant"].astype(str)
            ) != {source_variant}:
                raise ValueError(
                    f"{path} does not contain only variant {source_variant}"
                )
            if "ablation" not in frame or set(
                frame["ablation"].astype(str)
            ) != {expected_ablation}:
                raise ValueError(
                    f"{path} does not contain ablation {expected_ablation}"
                )
            metrics = calculate_metrics(frame)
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


def write_aggregation(
    output_dir: Path,
    rows: list[dict[str, Any]],
    *,
    csv_name: str = "seed_aggregates.csv",
    markdown_name: str = "seed_aggregates.md",
    title: str = "# Validation-only seed aggregation",
) -> None:
    if not rows:
        raise ValueError("no validation run metrics are available to aggregate")
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / csv_name, index=False)
    lines = [
        title,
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
    (output_dir / markdown_name).write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def aggregate_common_mask_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for variant, seed, _frame, rescored, dropped_keys in iter_common_mask_runs():
        metrics = calculate_metrics(rescored.reset_index())
        records.append(
            {
                "variant": variant,
                "seed": seed,
                "keys_dropped": dropped_keys,
                **metrics,
            }
        )
    return records


def aggregate_common_mask_metrics(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        variant_records = [row for row in records if row["variant"] == variant]
        if {int(row["seed"]) for row in variant_records} != set(SEEDS):
            raise RuntimeError(
                f"Expected seeds {SEEDS} for {variant} common-mask aggregation"
            )
        cell_counts = {int(row["valid_cells"]) for row in variant_records}
        if cell_counts != {COMMON_MASK_CELL_COUNT}:
            raise ValueError(f"Unexpected common-mask cell counts for {variant}")
        for metric in METRIC_NAMES:
            mean, standard_deviation = seed_mean_std(
                [float(row[metric]) for row in variant_records]
            )
            rows.append(
                {
                    "variant": variant,
                    "metric": metric,
                    "seed_count": len(variant_records),
                    "cell_count": COMMON_MASK_CELL_COUNT,
                    "seed_mean": mean,
                    "sample_sd": standard_deviation,
                    "seeds": ",".join(
                        str(seed) for seed in SEEDS
                    ),
                }
            )
    return rows


def write_common_mask_aggregation(
    output_dir: Path, rows: list[dict[str, Any]]
) -> None:
    if not rows:
        raise ValueError("no common-mask validation metrics are available")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "seed_aggregates_common_mask.csv"
    markdown_path = output_dir / "seed_aggregates_common_mask.md"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    lines = [
        "# Validation-only common-mask seed aggregation",
        "",
        "A/B/C were rescored on the D/F seed-42 validation mask.",
        "All variants use 159,075 validation cells; frozen A/B/C results on "
        "161,835 cells remain in `results/phase2`.",
        "Values are seed means ± sample standard deviations (`ddof=1`) "
        "across seeds 42, 43, and 44.",
        "",
        "| Variant | Metric | Seeds | Cell count | Mean ± sample SD |",
        "|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['variant']} | {row['metric']} | {row['seed_count']} | "
            f"{row['cell_count']:,} | "
            f"{float(row['seed_mean']):.6f} ± {float(row['sample_sd']):.6f} |"
        )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def aggregate_three_seed_metrics(run_parent: Path) -> Path | None:
    seed_dirs = [run_parent / f"seed_{seed}" for seed in SEEDS]
    if not all(seed_dir.is_dir() for seed_dir in seed_dirs):
        return None
    metrics_paths = [seed_dir / "metrics.json" for seed_dir in seed_dirs]
    if not all(metrics_path.is_file() for metrics_path in metrics_paths):
        return None

    seed_metrics = [
        json.loads(metrics_path.read_text(encoding="utf-8"))
        for metrics_path in metrics_paths
    ]
    if any(not isinstance(metrics, dict) for metrics in seed_metrics):
        raise ValueError(f"Expected metric objects in {run_parent}")
    expected_keys = set(seed_metrics[0])
    if any(set(metrics) != expected_keys for metrics in seed_metrics[1:]):
        raise ValueError(f"Seed metrics have different keys in {run_parent}")

    def summarize(values: list[Any]) -> Any:
        first_value = values[0]
        if isinstance(first_value, dict):
            expected_nested_keys = set(first_value)
            if any(
                not isinstance(value, dict)
                or set(value) != expected_nested_keys
                for value in values[1:]
            ):
                raise ValueError("Nested seed metrics have different keys")
            return {
                key: summarize([value[key] for value in values])
                for key in first_value
            }
        if isinstance(first_value, bool) or not isinstance(first_value, (int, float)):
            raise ValueError(f"Expected numeric validation metric, got {first_value!r}")
        numeric_values = np.asarray(values, dtype=np.float64)
        mean = float(np.mean(numeric_values))
        standard_deviation = float(np.std(numeric_values, ddof=1))
        return {
            "mean": mean,
            "std": standard_deviation,
            "mean ± sd": f"{mean:.2f} ± {standard_deviation:.2f}",
        }

    summary = {
        "seeds": list(SEEDS),
        **{
            key: summarize([metrics[key] for metrics in seed_metrics])
            for key in sorted(expected_keys)
        },
    }
    summary_path = run_parent / "summary_3seeds.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate validation metrics across Phase 2 and Phase 3 seeds."
    )
    parser.add_argument(
        "--check-phase2",
        action="store_true",
        help="reproduce A/B/C MAE means from the existing summary without writing output",
    )
    parser.add_argument(
        "--common-mask",
        action="store_true",
        help="rescore all variants on D seed 42's validation mask",
    )
    parser.add_argument(
        "--dataset",
        choices=("e",),
        help="aggregate only E_dense and E_sparse validation predictions",
    )
    args = parser.parse_args()
    if args.dataset and (args.check_phase2 or args.common_mask):
        parser.error("--dataset e cannot be combined with other aggregation modes")
    if args.check_phase2 and args.common_mask:
        parser.error("--check-phase2 and --common-mask cannot be combined")
    if args.dataset == "e":
        records = aggregate_e_records()
        rows = aggregate_metrics(records)
        output_dir = RESULTS_DIR / "phase3_e"
        write_aggregation(
            output_dir,
            rows,
            csv_name="seed_aggregates_e.csv",
            markdown_name="seed_aggregates_e.md",
            title="# Validation-only Beijing E seed aggregation",
        )
        print(f"wrote {output_dir / 'seed_aggregates_e.csv'}")
        print(f"wrote {output_dir / 'seed_aggregates_e.md'}")
        return
    if args.common_mask:
        records = aggregate_common_mask_records()
        rows = aggregate_common_mask_metrics(records)
        output_dir = RESULTS_DIR / "phase3"
        write_common_mask_aggregation(output_dir, rows)
        print(
            f"wrote {output_dir / 'seed_aggregates_common_mask.csv'}"
        )
        print(
            f"wrote {output_dir / 'seed_aggregates_common_mask.md'}"
        )
        return
    records = aggregate_records()
    if args.check_phase2:
        for message in validate_phase2_mae(records):
            print(message)
        return
    rows = aggregate_metrics(records)
    output_dir = RESULTS_DIR / "phase3"
    write_aggregation(output_dir, rows)
    print(f"wrote {output_dir / 'seed_aggregates.csv'}")
    print(f"wrote {output_dir / 'seed_aggregates.md'}")


if __name__ == "__main__":
    main()
