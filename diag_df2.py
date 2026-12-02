import json
from pathlib import Path
import numpy as np

def show(o, p="", depth=0):
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, (dict, list)) and depth < 3:
                print("   " + p + str(k) + ":", type(v).__name__)
                show(v, p + str(k) + ".", depth + 1)
            else:
                print("   " + p + str(k), "=", str(v)[:90])

for name in ["data_D_zero_filled_masked", "data_F_diurnal_wind_uv"]:
    d = Path("data/processed") / name
    print("\n=====", name)
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    print("  metadata top-level keys:", list(meta.keys()))
    show(meta)
    for split in ["train", "validation"]:
        raw = np.load(d / split / "PM25_raw.npy").astype(np.float64)
        m = np.load(d / split / "M_mask.npy")
        obs = np.isfinite(raw) & (m > 0)
        print(f"  {split}: raw cells {raw.size} | finite {int(np.isfinite(raw).sum())} | mask>0 {int((m > 0).sum())} | observed {int(obs.sum())} | raw max {np.nanmax(raw[obs]):.2f}")
        yp = d / split / "Y_target.npy"
        if yp.exists():
            y = np.load(yp).astype(np.float64)
            print(f"  {split}: Y_target finite {int(np.isfinite(y).sum())} min {np.nanmin(y):.4f} max {np.nanmax(y):.4f}")
            o = obs & np.isfinite(y)
            if o.sum() > 10:
                slope, icpt = np.polyfit(np.log1p(raw[o]), y[o], 1)
                std, mean = 1.0 / slope, -icpt / slope
                err = np.abs(np.expm1(y[o] * std + mean) - raw[o])
                print(f"  {split}: fitted mean {mean:.6f} std {std:.6f} | max abs error {err.max():.5f} | cells with error > 1e-3: {int((err > 1e-3).sum())}")