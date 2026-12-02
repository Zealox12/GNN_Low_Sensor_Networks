import json
from pathlib import Path
import numpy as np

for name in ["data_D_zero_filled_masked", "data_F_diurnal_wind_uv"]:
    d = Path("data/processed") / name
    print("\n=====", name, "exists:", d.exists())
    for f in sorted(d.rglob("*")):
        if f.is_file() and f.suffix in (".npy", ".json", ".csv"):
            shape = ""
            if f.suffix == ".npy":
                try:
                    shape = str(np.load(f, mmap_mode="r").shape)
                except Exception:
                    shape = "unreadable"
            print("  ", f.relative_to(d), shape)
    print("  scaler_stats.json present:", (d / "scaler_stats.json").exists())
    try:
        t = json.loads((d / "metadata.json").read_text(encoding="utf-8"))["pm25"]["transform"]
        mean, std = t["mean"], t["std"]
        print("  metadata transform:", t.get("transform"), mean, std)
        zp, rp = d / "validation" / "Y_target.npy", d / "validation" / "Y_target_raw.npy"
        if zp.exists() and rp.exists():
            z, raw = np.load(zp).astype(np.float64), np.load(rp).astype(np.float64)
            ok = np.isfinite(z) & np.isfinite(raw)
            bad = ok & ~np.isclose(np.expm1(z * std + mean), raw, rtol=1e-5, atol=1e-4)
            print("  validation cells:", int(ok.sum()), "| mismatching:", int(bad.sum()))
            if bad.any():
                print("  raw at mismatches min/max:", raw[bad].min(), raw[bad].max())
        else:
            print("  no validation Y_target / Y_target_raw files to check")
    except Exception as e:
        print("  could not check:", repr(e))