import json
from pathlib import Path

import numpy as np


VARIANT_NAMES = {
    "data_A_baseline": "A",
    "data_B_log_transform": "B",
    "data_C_clipped_log_transform": "C",
    "data_D_zero_filled_masked": "D",
    "data_F_diurnal_wind_uv": "F",
    "KDD_Dense": "E_dense",
    "KDD_Sparse": "E_sparse",
}

VARIANT_TARGET_TRANSFORMS = {
    "A": "zscore",
    "B": "log1p_zscore",
    "C": "log1p_zscore",
    "D": "log1p_zscore",
    "F": "log1p_zscore",
    "E_dense": "log1p_zscore",
    "E_sparse": "log1p_zscore",
}


def target_transform_name(variant: str) -> str:
    try:
        return VARIANT_TARGET_TRANSFORMS[variant]
    except KeyError as error:
        raise ValueError(f"Unknown data variant: {variant!r}") from error


def inverse_transform(
    values: np.ndarray,
    variant: str,
    mean: float,
    std: float,
) -> np.ndarray:
    """Convert standardized PM2.5 predictions to original units (ug/m3)."""
    if variant not in {"A", "B", "C", "D", "F", "E_dense", "E_sparse"}:
        raise ValueError(f"Unknown data variant: {variant!r}")
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError(f"Invalid PM2.5 normalization statistics: mean={mean}, std={std}")

    transformed = np.asarray(values) * std + mean
    if variant == "A":
        return transformed
    if variant in {"D", "F", "E_dense", "E_sparse"}:
        return np.expm1(transformed)
    return np.maximum(np.expm1(transformed), 0)


def load_target_transform(data_dir: str | Path) -> tuple[str, float, float]:
    """Read the variant and PM2.5 training statistics from dataset metadata."""
    data_path = Path(data_dir)
    metadata_path = data_path / "metadata.json"
    if not metadata_path.is_file():
        metadata_path = data_path / "meta" / "handoff_info.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    variant = metadata.get("variant") or VARIANT_NAMES.get(data_path.name)
    if variant not in {"A", "B", "C", "D", "F", "E_dense", "E_sparse"}:
        raise ValueError(f"Could not identify supported variant for {data_path}")

    if "pm25" in metadata:
        pm25_stats = metadata["pm25"]["transform"]
    elif "pm25_transform" in metadata:
        pm25_stats = metadata["pm25_transform"]
    else:
        pm25_stats = metadata["zscore_stats_train_only"]["pm25"]
    mean, std = float(pm25_stats["mean"]), float(pm25_stats["std"])
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError(f"Invalid PM2.5 normalization statistics in {metadata_path}")
    return variant, mean, std
