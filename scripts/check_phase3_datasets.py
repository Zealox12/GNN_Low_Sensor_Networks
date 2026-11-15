from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import VARIANT_CHANNELS, VARIANT_DATA_DIRS
from src.engine.continuous_dataset import ContinuousWindowDataset
from src.engine.handoff_dataset import HandoffDataset
from src.engine.phase3_pipeline import audit_d_f_graph_equivalence


def assert_c_d_mask_equality(split: str) -> None:
    c_dataset = HandoffDataset(VARIANT_DATA_DIRS["C"], split)
    d_dataset = ContinuousWindowDataset(
        VARIANT_DATA_DIRS["D"],
        "D",
        split,
        channel_count=VARIANT_CHANNELS["D"],
    )
    d_window_masks = np.stack(
        [
            d_dataset[index]["Y_mask"].numpy()
            for index in range(len(d_dataset))
        ]
    )
    if c_dataset.mask.shape != d_window_masks.shape:
        raise AssertionError(
            f"C/D {split} mask shapes differ: "
            f"{c_dataset.mask.shape} vs {d_window_masks.shape}"
        )
    differing_entries = int(np.count_nonzero(c_dataset.mask != d_window_masks))
    print(
        f"C_vs_D_mask {split}: c_cells={int(c_dataset.mask.sum())} "
        f"d_cells={int(d_window_masks.sum())} "
        f"differing_entries={differing_entries} "
        f"total_entries={c_dataset.mask.size}"
    )
    if differing_entries:
        raise AssertionError(
            f"C/D {split} target masks differ at {differing_entries} entries"
        )


def main() -> None:
    for variant in ("D", "F"):
        for split in ("train", "validation"):
            dataset = ContinuousWindowDataset(
                VARIANT_DATA_DIRS[variant],
                variant,
                split,
                channel_count=VARIANT_CHANNELS[variant],
            )
            print(
                f"{variant} {split}: windows={len(dataset)} "
                f"valid_cells={dataset.valid_cell_count} "
                f"yesterday_observed_cells={dataset.yesterday_valid_cell_count} "
                f"last_observed_cells={dataset.last_observed_valid_cell_count}"
            )
    for split in ("train", "validation"):
        assert_c_d_mask_equality(split)
        dataset = HandoffDataset(VARIANT_DATA_DIRS["C"], split)
        print(
            f"C {split}: windows={len(dataset)} "
            f"valid_cells={int(dataset.mask.sum())}"
        )

    graph_report = audit_d_f_graph_equivalence()
    print("D_vs_F_graph_equivalence=" + json.dumps(graph_report, sort_keys=True))
    if graph_report["nonzero_speed_mismatches"]:
        raise RuntimeError(
            "D/F graph mismatches occur at nonzero wind speeds and are unexplained."
        )
    if graph_report["mismatches"]:
        print(
            "graph_mismatch_explanation=zero-speed Wind_UV vectors contain no "
            "direction; rebuilt F graphs use self-loops only at those source nodes"
        )


if __name__ == "__main__":
    main()
