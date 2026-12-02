import json
from pathlib import Path
import numpy as np

for name in ["data_D_zero_filled_masked", "data_F_diurnal_wind_uv"]:
    d = Path("data/processed") / name
    t = json.loads((d / "metadata.json").read_text(encoding="utf-8"))["pm25_transform"]
    mean, std, clip = t["mean"], t["std"], t["clip_upper"]
    print("\n=====", name, "| stored mean", mean, "| std", std, "| clip_upper", clip)
    for split in ["train", "validation"]:
        raw = np.load(d / split / "PM25_raw.npy").astype(np.float64)
        obs = (np.load(d / split / "M_mask.npy") > 0) & np.isfinite(raw)
        print(f"  {split}: observed {int(obs.sum())} | raw above clip bound: {int((obs & (raw > clip)).sum())} | raw max {raw[obs].max():.1f}")
        arrays = [("X_features[...,0]", np.load(d / split / "X_features.npy")[..., 0])]
        yp = d / split / "Y_target.npy"
        if yp.exists():
            arrays.append(("Y_target", np.load(yp)))
        for label, arr in arrays:
            inv = np.expm1(arr.astype(np.float64) * std + mean)
            bad = obs & ~np.isclose(inv, raw, rtol=1e-5, atol=1e-4)
            msg = f"  {split} {label}: cells not matching raw: {int(bad.sum())}"
            if bad.any():
                msg += f" | raw min/max at mismatches {raw[bad].min():.1f}/{raw[bad].max():.1f} | inverse max {inv[bad].max():.1f}"
            print(msg)