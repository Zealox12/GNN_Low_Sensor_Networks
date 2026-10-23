import argparse
import csv
import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


GAP_SAMPLES = 48
LOOKBACK = 24
HORIZON = 24
SPLITS = ("train", "val", "test")
ARRAY_NAMES = (
    "X_history",
    "Wind_Graphs",
    "Future_Meteo",
    "Y_target",
    "Y_target_raw",
    "Y_mask",
)


def read_sample_times(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_sample_times(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("sample", "history_start", "target_start"))
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow({"sample": index, **row})


def transform_features(x: np.ndarray) -> np.ndarray:
    assert x.ndim == 4 and x.shape[1:] == (LOOKBACK, 5, 6), x.shape
    # The handoff stores direction as degrees / 360; encode it on the unit circle.
    angle = x[..., 4:5] * np.float32(2.0 * np.pi)
    transformed = np.concatenate(
        (x[..., :4], np.sin(angle), np.cos(angle), x[..., 5:6]), axis=-1
    ).astype(np.float32, copy=False)
    assert transformed.shape == (*x.shape[:-1], 7), transformed.shape
    assert np.isfinite(transformed).all()
    return transformed


def window_interval(row: dict[str, str]) -> tuple[datetime, datetime]:
    start = datetime.fromisoformat(row["history_start"])
    # History and target are consecutive 24-hour blocks: 48 hourly timestamps total.
    return start, start + timedelta(hours=LOOKBACK + HORIZON - 1)


def assert_disjoint(sample_rows: dict[str, list[dict[str, str]]]) -> None:
    for left_name, right_name in zip(SPLITS, SPLITS[1:]):
        left_end = max(window_interval(row)[1] for row in sample_rows[left_name])
        right_start = min(window_interval(row)[0] for row in sample_rows[right_name])
        assert left_end < right_start, (
            f"{left_name}/{right_name} windows overlap: {left_end} >= {right_start}"
        )


def fit_strict_stats(
    source: Path,
    source_info: dict,
    train_end: datetime,
) -> dict[str, dict[str, float]]:
    stage_dir = source.parent / "stages"
    raw = pd.read_csv(stage_dir / "stage1_raw_with_nan.csv", parse_dates=["timestamp"])
    complete = pd.read_csv(stage_dir / "stage3_ffill_complete.csv", parse_dates=["timestamp"])
    train_period = raw[raw["timestamp"] <= train_end]
    weather_period = complete[complete["timestamp"] <= train_end]

    pm25 = train_period["pm25"].dropna().to_numpy(dtype=np.float64)
    if pm25.size == 0:
        raise ValueError("No observed PM2.5 values available in the shortened training interval")
    stats: dict[str, dict[str, float]] = {
        "pm25": {"mean": float(pm25.mean()), "std": float(pm25.std())}
    }
    for source_column, stat_name in (
        ("temperature_2m", "temperature_2m"),
        ("relative_humidity_2m", "relative_humidity_2m"),
        ("wind_speed", "wind_speed"),
    ):
        # stage3 contains the imputed weather values actually used by the model.
        values = weather_period[source_column].dropna().to_numpy(dtype=np.float64)
        stats[stat_name] = {"mean": float(values.mean()), "std": float(values.std())}
    for name, values in stats.items():
        if values["std"] <= 0 or not np.isfinite(values["std"]):
            raise ValueError(f"Invalid training-only standard deviation for {name}: {values['std']}")
    return stats


def renormalize_array(
    array_name: str,
    values: np.ndarray,
    old_stats: dict,
    new_stats: dict,
) -> np.ndarray:
    if array_name == "X_history":
        x = transform_features(values)
        raw_channels = (
            (0, "pm25", "pm25"),
            (1, "temperature_2m", "temperature_2m"),
            (2, "relative_humidity_2m", "relative_humidity_2m"),
            (3, "wind_speed", "wind_speed"),
        )
        for channel, old_key, new_key in raw_channels:
            old = old_stats[old_key]
            new = new_stats[new_key]
            raw_values = values[..., channel] * np.float32(old["std"]) + np.float32(old["mean"])
            x[..., channel] = (raw_values - np.float32(new["mean"])) / np.float32(new["std"])
        return x.astype(np.float32, copy=False)
    if array_name == "Future_Meteo":
        result = values.copy().astype(np.float32, copy=False)
        for channel, old_key, new_key in (
            (0, "temperature_2m", "temperature_2m"),
            (1, "relative_humidity_2m", "relative_humidity_2m"),
        ):
            old = old_stats[old_key]
            new = new_stats[new_key]
            raw_values = result[..., channel] * np.float32(old["std"]) + np.float32(old["mean"])
            result[..., channel] = (raw_values - np.float32(new["mean"])) / np.float32(new["std"])
        return result
    if array_name == "Y_target":
        raise RuntimeError("Y_target is rebuilt from Y_target_raw in strict mode")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare leak-free T0 handoff splits.")
    parser.add_argument("--source", type=Path, default=Path("data/processed/handoff"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/handoff_t0"))
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--gap-samples", type=int, default=GAP_SAMPLES)
    parser.add_argument("--strict-train-scaling", action="store_true")
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1")
    if args.gap_samples < HORIZON + LOOKBACK:
        parser.error("--gap-samples must be at least 48 to prevent window overlap")

    source_meta = args.source / "meta"
    train_rows = read_sample_times(source_meta / "train_sample_times.csv")
    test_rows = read_sample_times(source_meta / "test_sample_times.csv")
    train_count = len(train_rows)
    val_requested = round(train_count * args.val_fraction)
    val_start = train_count - val_requested
    train_stop = val_start - args.gap_samples
    val_stop = train_count - args.gap_samples
    if train_stop <= 0 or val_stop <= val_start:
        parser.error("split fractions and gap leave an empty train or validation split")

    indices = {
        "train": np.arange(0, train_stop),
        "val": np.arange(val_start, val_stop),
        "test": np.arange(len(test_rows)),
    }
    split_rows = {
        "train": [train_rows[i] for i in indices["train"]],
        "val": [train_rows[i] for i in indices["val"]],
        "test": test_rows,
    }
    assert_disjoint(split_rows)

    source_info = json.loads((source_meta / "handoff_info.json").read_text(encoding="utf-8"))
    strict_stats = None
    if args.strict_train_scaling:
        cutoff = window_interval(split_rows["train"][-1])[1]
        strict_stats = fit_strict_stats(args.source, source_info, cutoff)

    args.output.mkdir(parents=True, exist_ok=True)
    output_meta = args.output / "meta"
    output_meta.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_meta / "stations_selected.csv", output_meta / "stations_selected.csv")
    for split in SPLITS:
        (args.output / split).mkdir(parents=True, exist_ok=True)
        write_sample_times(output_meta / f"{split}_sample_times.csv", split_rows[split])

    counts: dict[str, int] = {}
    for array_name in ARRAY_NAMES:
        train_array = np.load(args.source / "train" / f"{array_name}.npy", mmap_mode="r")
        test_array = np.load(args.source / "test" / f"{array_name}.npy", mmap_mode="r")
        assert train_array.shape[0] == train_count, (array_name, train_array.shape, train_count)
        assert test_array.shape[0] == len(test_rows), (array_name, test_array.shape, len(test_rows))
        for split, sample_indices in indices.items():
            source_array = test_array if split == "test" else train_array
            selected = np.asarray(source_array[sample_indices])
            if strict_stats is not None and array_name == "Y_target":
                raw_source_split = "test" if split == "test" else "train"
                target_raw = np.asarray(
                    np.load(args.source / raw_source_split / "Y_target_raw.npy", mmap_mode="r")[sample_indices]
                )
                selected = ((target_raw - strict_stats["pm25"]["mean"]) / strict_stats["pm25"]["std"]).astype(np.float32)
                selected[~np.isfinite(target_raw)] = np.nan
            elif strict_stats is not None:
                selected = renormalize_array(
                    array_name, selected, source_info["zscore_stats_train_only"], strict_stats
                )
            elif array_name == "X_history":
                selected = transform_features(selected)
            np.save(args.output / split / f"{array_name}.npy", selected)
    if strict_stats is not None:
        scaler_path = output_meta / "scaler.json"
        scaler_path.write_text(json.dumps({"fit_split": "strict_train_only", **strict_stats}, indent=2) + "\n", encoding="utf-8")

    output_info = {
        **source_info,
        "x_features": [
            "pm25_z",
            "temperature_z",
            "humidity_z",
            "wind_speed_z",
            "wind_direction_sin",
            "wind_direction_cos",
            "imputed_flag",
        ],
        "wind_direction_encoding": "sin/cos of radians converted from handoff degrees / 360",
        "t0_split": {
            "train_samples": len(indices["train"]),
            "val_samples": len(indices["val"]),
            "test_samples": len(indices["test"]),
            "gap_samples": args.gap_samples,
            "val_fraction_of_original_train": args.val_fraction,
            "split_windows_disjoint": True,
        },
        "source_handoff": str(args.source),
    }
    if strict_stats is not None:
        output_info["zscore_stats_train_only"] = strict_stats
        output_info["scaler_fit_interval_end"] = cutoff.isoformat(sep=" ")
        output_info["scaler_fit_method"] = "observed raw PM2.5 from stage1; imputed weather from stage3; rows no later than final retained training window end"
    (output_meta / "handoff_info.json").write_text(
        json.dumps(output_info, indent=2) + "\n", encoding="utf-8"
    )

    print(f"output: {args.output}")
    for split in SPLITS:
        rows = split_rows[split]
        start = window_interval(rows[0])[0]
        end = window_interval(rows[-1])[1]
        x_shape = (len(rows), LOOKBACK, 5, 7)
        y_shape = (len(rows), HORIZON, 5)
        print(f"{split}: samples={len(rows)} windows={start}..{end} X={x_shape} Y={y_shape}")
    print(f"gaps: {args.gap_samples} sample starts at train/val and val/test boundaries")
    print("window overlap: none")
    print("features: F=7 (wind direction sin/cos); graph arrays unchanged")


if __name__ == "__main__":
    main()