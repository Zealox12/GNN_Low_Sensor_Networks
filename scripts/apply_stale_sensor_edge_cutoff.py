import argparse
import csv
import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


SPLITS = ("train", "val", "test")
ARRAYS = (
    "X_history",
    "Wind_Graphs",
    "Future_Meteo",
    "Y_target",
    "Y_target_raw",
    "Y_mask",
)
LOOKBACK = 24


def raw_missing_streaks(stage1_path: Path) -> tuple[pd.DatetimeIndex, np.ndarray]:
    raw = pd.read_csv(stage1_path, parse_dates=["timestamp"])
    raw = raw.sort_values(["timestamp", "node_id"])
    timestamps = pd.DatetimeIndex(sorted(raw["timestamp"].unique()))
    node_ids = sorted(raw["node_id"].unique(), key=int)
    expected_rows = len(timestamps) * len(node_ids)
    if len(raw) != expected_rows:
        raise ValueError(f"stage1 expected {expected_rows} timestamp/node rows; found {len(raw)}")

    missing = raw["pm25"].isna().to_numpy().reshape(len(timestamps), len(node_ids))
    streaks = np.zeros_like(missing, dtype=np.uint16)
    for hour in range(len(timestamps)):
        if hour:
            streaks[hour] = np.where(missing[hour], streaks[hour - 1] + 1, 0)
        else:
            streaks[hour] = missing[hour].astype(np.uint16)
    return timestamps, streaks


def apply_outgoing_edge_cutoff(
    adjacency: np.ndarray,
    source_streaks: np.ndarray,
    max_stale_hours: int,
) -> tuple[np.ndarray, int, int]:
    """Mask A[source,target] when that source's raw sensor gap exceeds cap."""
    assert adjacency.ndim == 4 and adjacency.shape[-1] == adjacency.shape[-2], adjacency.shape
    assert source_streaks.shape == adjacency.shape[:2] + (adjacency.shape[-1],), (
        source_streaks.shape,
        adjacency.shape,
    )
    stale_sources = source_streaks > max_stale_hours  # (S, T, source)
    stale_edge_rows = stale_sources[..., :, None]
    removed = int(np.count_nonzero((adjacency != 0) & stale_edge_rows))
    total_edges = int(np.count_nonzero(adjacency))
    masked = np.where(stale_edge_rows, 0, adjacency).astype(np.int8, copy=False)
    assert masked.shape == adjacency.shape and masked.dtype == np.int8
    assert np.all(masked.sum(axis=-1)[stale_sources] == 0)
    return masked, removed, total_edges


def read_sample_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sever outgoing wind edges from sensors with long consecutive raw PM2.5 gaps."
    )
    parser.add_argument("--source", type=Path, default=Path("data/processed/handoff_t0_strict"))
    parser.add_argument("--stage1", type=Path, default=Path("data/processed/stages/stage1_raw_with_nan.csv"))
    parser.add_argument("--max-stale-hours", type=int, choices=(6, 12), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(f"{args.source}_gap{args.max_stale_hours}")

    timestamps, streaks = raw_missing_streaks(args.stage1)
    timestamp_to_index = {timestamp: index for index, timestamp in enumerate(timestamps)}
    first_timestamp = timestamps[0]

    output.mkdir(parents=True, exist_ok=True)
    out_meta = output / "meta"
    out_meta.mkdir(parents=True, exist_ok=True)
    for metadata_file in (args.source / "meta").iterdir():
        if metadata_file.is_file():
            shutil.copy2(metadata_file, out_meta / metadata_file.name)

    total_removed = 0
    total_original = 0
    for split in SPLITS:
        (output / split).mkdir(parents=True, exist_ok=True)
        for name in ARRAYS:
            src_path = args.source / split / f"{name}.npy"
            array = np.load(src_path, mmap_mode="r")
            if name != "Wind_Graphs":
                np.save(output / split / f"{name}.npy", np.asarray(array))
                continue

            rows = read_sample_rows(args.source / "meta" / f"{split}_sample_times.csv")
            assert len(rows) == array.shape[0], (split, len(rows), array.shape)
            source_streaks = np.empty((len(rows), LOOKBACK, 5), dtype=np.uint16)
            for sample_index, row in enumerate(rows):
                start = datetime.fromisoformat(row["history_start"])
                elapsed = int((start - first_timestamp.to_pydatetime()).total_seconds() // 3600)
                for step in range(LOOKBACK):
                    timestamp_index = elapsed + step
                    if timestamp_index < 0 or timestamp_index >= len(timestamps):
                        raise ValueError(f"window timestamp is outside raw stage1 range: {start} + {step}h")
                    source_streaks[sample_index, step] = streaks[timestamp_index]

            masked, removed, count = apply_outgoing_edge_cutoff(
                np.asarray(array), source_streaks, args.max_stale_hours
            )
            np.save(output / split / f"{name}.npy", masked)
            total_removed += removed
            total_original += count
            print(
                f"{split}: A={masked.shape} dtype={masked.dtype} "
                f"raw_edges={count} removed={removed} remaining={int(masked.sum())}"
            )

    metadata_path = out_meta / "handoff_info.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["stale_sensor_edge_cutoff"] = {
        "rule": "zero all outgoing adjacency entries A[source,target] when consecutive raw stage1 PM2.5 missing hours exceed threshold",
        "max_stale_hours": args.max_stale_hours,
        "threshold_comparison": ">",
        "source": "data/processed/stages/stage1_raw_with_nan.csv",
        "removed_edges_total_across_overlapping_samples": total_removed,
        "original_edges_total_across_overlapping_samples": total_original,
        "self_loops": "not stored; GATConv adds self-loops, so isolated stations retain their self-message",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"output={output}")
    print(f"removed_edges={total_removed}/{total_original} ({100 * total_removed / max(total_original, 1):.2f}%)")
    print(f"cutoff: outgoing edges disabled after >{args.max_stale_hours} consecutive missing raw PM2.5 hours")


if __name__ == "__main__":
    main()