import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import SEED, VARIANT_DATA_DIRS
from scripts.run_phase2 import model_config
from src.engine.handoff_dataset import HandoffDataset
from src.engine.training import seed_everything
from src.models.wind_gated_stgnn import WindGatedSTGNN


BATCH_SIZE = 32
MAX_ABSOLUTE_DIFFERENCE = 1e-4


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare initial-model validation predictions on CPU and CUDA."
    )
    parser.add_argument("--variant", choices=("A", "B", "C"), default="A")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/phase2/data_A_baseline/smoke/device_parity.json"),
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable; the CPU/CUDA parity check cannot run.")

    data_dir = VARIANT_DATA_DIRS[args.variant]
    seed_everything(args.seed)
    cpu_model = WindGatedSTGNN(**model_config(use_weather_lstm=False))
    cpu_model.eval()
    initial_state = {
        name: value.detach().cpu().clone()
        for name, value in cpu_model.state_dict().items()
    }
    dataset = HandoffDataset(data_dir, "validation")
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    x, adjacency, future_meteo, _, _ = next(iter(loader))
    with torch.no_grad():
        cpu_prediction = cpu_model(x, adjacency, future_meteo).numpy()

    cuda_model = WindGatedSTGNN(**model_config(use_weather_lstm=False))
    cuda_model.load_state_dict(initial_state)
    if any(
        not torch.equal(initial_state[name], value.cpu())
        for name, value in cuda_model.state_dict().items()
    ):
        raise RuntimeError("CPU and CUDA models do not share identical initial weights.")
    cuda_model.to(torch.device("cuda"))
    cuda_model.eval()
    with torch.no_grad():
        cuda_prediction = cuda_model(
            x.to("cuda"),
            adjacency.to("cuda"),
            future_meteo.to("cuda"),
        ).cpu().numpy()
    torch.cuda.synchronize()

    max_difference = float(np.max(np.abs(cpu_prediction - cuda_prediction)))
    report: dict[str, Any] = {
        "variant": args.variant,
        "weather_mode": "oracle future weather (ERA5 actuals)",
        "seed": args.seed,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(0),
        "validation_batch_size": BATCH_SIZE,
        "initial_weights_identical": True,
        "prediction_shape": list(cpu_prediction.shape),
        "max_absolute_difference_standardized": max_difference,
        "tolerance": MAX_ABSOLUTE_DIFFERENCE,
        "passed": max_difference <= MAX_ABSOLUTE_DIFFERENCE,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"device=cuda device_name={report['cuda_device']} seed={args.seed} "
        f"weights=identical max_abs_diff_standardized={max_difference:.9g} "
        f"tolerance={MAX_ABSOLUTE_DIFFERENCE:.1e} passed={report['passed']}"
    )
    print(f"report={args.output}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
