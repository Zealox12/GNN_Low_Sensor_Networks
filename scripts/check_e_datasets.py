from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import VARIANT_CHANNELS, VARIANT_DATA_DIRS, VARIANT_STATION_COUNTS
from src.engine.continuous_dataset import ContinuousWindowDataset


def _read_station_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return sorted(rows, key=lambda row: int(row["node_id"]))


def main() -> None:
    dense_dir = VARIANT_DATA_DIRS["E_dense"]
    sparse_dir = VARIANT_DATA_DIRS["E_sparse"]
    dense_rows = _read_station_rows(dense_dir / "stations_selected.csv")
    sparse_rows = _read_station_rows(sparse_dir / "stations_selected.csv")
    if len(dense_rows) != VARIANT_STATION_COUNTS["E_dense"]:
        raise ValueError(f"Unexpected dense station count: {len(dense_rows)}")
    if len(sparse_rows) != VARIANT_STATION_COUNTS["E_sparse"]:
        raise ValueError(f"Unexpected sparse station count: {len(sparse_rows)}")

    dense_positions = {
        row["station_id"]: int(row["node_id"]) for row in dense_rows
    }
    sparse_to_dense: list[int] = []
    print("sparse_station_mapping:")
    for row in sparse_rows:
        dense_node_id = int(row["dense_node_id"])
        if dense_positions.get(row["station_id"]) != dense_node_id:
            raise ValueError(
                f"Station mapping is inconsistent for {row['station_id']}"
            )
        sparse_to_dense.append(dense_node_id)
        print(
            f"  sparse_node={row['node_id']} station={row['station_id']} "
            f"dense_node={dense_node_id}"
        )

    for split in ("train", "validation"):
        datasets = {}
        for variant in ("E_dense", "E_sparse"):
            dataset = ContinuousWindowDataset(
                VARIANT_DATA_DIRS[variant],
                variant,
                split,
                channel_count=VARIANT_CHANNELS[variant],
                station_count=VARIANT_STATION_COUNTS[variant],
            )
            datasets[variant] = dataset
            print(
                f"{variant} {split}: windows={len(dataset)} "
                f"valid_cells={dataset.valid_cell_count} "
                f"yesterday_observed_cells="
                f"{dataset.yesterday_valid_cell_count} "
                f"last_observed_cells="
                f"{dataset.last_observed_valid_cell_count}"
            )

        dense_mask = datasets["E_dense"].mask[:, sparse_to_dense]
        sparse_mask = datasets["E_sparse"].mask
        if dense_mask.shape != sparse_mask.shape:
            raise ValueError(
                f"Dense/Sparse {split} mask shapes differ: "
                f"{dense_mask.shape} vs {sparse_mask.shape}"
            )
        differences = dense_mask != sparse_mask
        sparse_extra_missing = int(
            np.count_nonzero((dense_mask > 0) & (sparse_mask == 0))
        )
        sparse_only_valid = int(
            np.count_nonzero((dense_mask == 0) & (sparse_mask > 0))
        )
        print(
            f"dense_sparse_mask_subset {split}: "
            f"differing_entries={int(np.count_nonzero(differences))} "
            f"sparse_extra_missing={sparse_extra_missing} "
            f"sparse_only_valid={sparse_only_valid} "
            f"total_entries={differences.size}"
        )
        for sparse_node, station_id in enumerate(
            row["station_id"] for row in sparse_rows
        ):
            print(
                f"  station={station_id} "
                f"differing_entries={int(np.count_nonzero(differences[:, sparse_node]))}"
            )


if __name__ == "__main__":
    main()
