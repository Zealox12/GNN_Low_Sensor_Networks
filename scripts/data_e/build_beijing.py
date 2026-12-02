from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_e.beijing_build import build_beijing


def _format_summary(summary: dict[str, Any]) -> str:
    header = (
        "variant       N  windows(train/val/test)  expected_val_cells"
        "  expected_val_cells_dense  observed_share(val)"
    )
    rows = [header]
    for row in summary["table"]:
        counts = row["window_counts"]
        rows.append(
            f"{row['variant']:<14} {row['N']:>2}  "
            f"{counts['train']}/{counts['validation']}/{counts['test']} "
            f"{row['expected_val_cells']:>19} "
            f"{row['expected_val_cells_dense']:>25} "
            f"{row['target_station_observed_share_by_split']['validation']:.6f}"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build all six Beijing Dataset E variants."
    )
    default_input = (
        REPO_ROOT
        / "data_e"
        / "data_beijing"
        / "external"
        / "beijing"
    )
    parser.add_argument("--input-dir", type=Path, default=default_input)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "data_e" / "built",
    )
    args = parser.parse_args()

    summary = build_beijing(args.input_dir, args.output_root)
    print(_format_summary(summary), flush=True)


if __name__ == "__main__":
    main()
