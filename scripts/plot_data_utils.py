import argparse
import csv
from pathlib import Path

import numpy as np

from config import VARIANT_DATA_DIRS


def add_variant_data_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--variant", choices=tuple(VARIANT_DATA_DIRS), default="A")
    parser.add_argument("--data-dir", type=Path)


def resolve_data_dir(variant: str, data_dir: Path | None) -> Path:
    return data_dir if data_dir is not None else VARIANT_DATA_DIRS[variant]


def normalize_split(split: str) -> str:
    normalized = "validation" if split == "val" else split
    if normalized not in {"train", "validation"}:
        raise PermissionError(
            f"Development plots may not access the {normalized!r} split."
        )
    return normalized


def load_stations(data_dir: Path) -> list[dict[str, str]]:
    path = data_dir / "stations_selected.csv"
    if not path.is_file():
        path = data_dir / "meta" / "stations_selected.csv"
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_sample_times(data_dir: Path, split: str) -> list[dict[str, str]]:
    split = normalize_split(split)
    meta_dir = data_dir / "meta"
    csv_names = [f"{split}_sample_times.csv"]
    if split == "validation":
        csv_names.append("val_sample_times.csv")
    for csv_name in csv_names:
        path = meta_dir / csv_name
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as file:
                return list(csv.DictReader(file))

    split_dir = data_dir / split
    history = np.load(split_dir / "timestamps_history_start.npy", mmap_mode="r")
    target = np.load(split_dir / "timestamps_target_start.npy", mmap_mode="r")
    history_text = np.datetime_as_string(history.astype("datetime64[ns]"), unit="s")
    target_text = np.datetime_as_string(target.astype("datetime64[ns]"), unit="s")
    return [
        {
            "history_start": history_time.replace("T", " "),
            "target_start": target_time.replace("T", " "),
        }
        for history_time, target_time in zip(history_text, target_text)
    ]
