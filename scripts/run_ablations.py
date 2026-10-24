import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SEED
from scripts.run_phase2 import (
    ABLATIONS,
    BATCH_SIZE,
    DEFAULT_EPOCHS,
    LEARNING_RATE,
    PATIENCE,
    run,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the controlled Phase 2 ablations for one data variant."
    )
    parser.add_argument("--variant", choices=("A", "B", "C"), required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    args = parser.parse_args()
    if args.batch_size != BATCH_SIZE:
        parser.error(f"Phase 2 batch size is fixed at {BATCH_SIZE}.")
    if args.learning_rate != LEARNING_RATE:
        parser.error(f"Phase 2 learning rate is fixed at {LEARNING_RATE}.")

    for ablation in ABLATIONS:
        print(
            f"starting ablation={ablation} variant={args.variant} "
            f"device={args.device} seed={args.seed}"
        )
        run(
            SimpleNamespace(
                mode="ablation",
                variant=args.variant,
                data_dir=args.data_dir,
                device=args.device,
                seed=args.seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                patience=args.patience,
                use_weather_lstm=False,
                ablation=ablation,
            )
        )


if __name__ == "__main__":
    main()
