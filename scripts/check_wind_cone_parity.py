from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import VARIANT_DATA_DIRS, VARIANT_STATION_COUNTS
from src.engine.continuous_dataset import (
    _station_coordinates,
    wind_features_to_graphs,
)


def main() -> None:
    data_dir = VARIANT_DATA_DIRS["D"]
    coordinates = _station_coordinates(
        data_dir,
        int(VARIANT_STATION_COUNTS["D"]),
    )
    for split in ("train", "validation"):
        split_dir = data_dir / split
        features = np.load(split_dir / "X_features.npy", mmap_mode="r")
        stored_graphs = np.load(
            split_dir / "Wind_Graphs.npy",
            mmap_mode="r",
        )
        rebuilt_by_angle = {
            angle: wind_features_to_graphs(
                features,
                coordinates,
                half_angle_deg=float(angle),
            )
            for angle in (45, 90, 135)
        }
        mismatch_fraction = float(
            np.not_equal(rebuilt_by_angle[45], stored_graphs).mean()
        )
        edge_counts = {
            angle: np.count_nonzero(graphs, axis=(1, 2))
            for angle, graphs in rebuilt_by_angle.items()
        }
        print(
            f"D {split}: fraction_mismatching_edges_at_45="
            f"{mismatch_fraction:.8f} "
            f"(denominator=all adjacency entries)"
        )
        for angle in (45, 90, 135):
            print(
                f"D {split}: half_angle_deg={angle} "
                f"mean_edges_per_step={float(edge_counts[angle].mean()):.6f}"
            )


if __name__ == "__main__":
    main()
