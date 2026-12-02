import json, shutil
from pathlib import Path
import numpy as np

d = Path("data/processed/data_C_clipped_log_transform")
t = json.loads((d / "metadata.json").read_text(encoding="utf-8"))["pm25"]["transform"]
mean, std = t["mean"], t["std"]
zp, rp = d / "validation" / "Y_target.npy", d / "validation" / "Y_target_raw.npy"
bak = zp.with_name("Y_target.before_fix.npy")
if not bak.exists():
    shutil.copy2(zp, bak)
z = np.load(zp)
raw = np.load(rp).astype(np.float64)
ok = np.isfinite(raw) & np.isfinite(z)
inv = np.expm1(z.astype(np.float64) * std + mean)
bad = ok & ~np.isclose(inv, raw, rtol=1e-5, atol=1e-4)
print("cells to fix:", int(bad.sum()))
z_new = z.copy()
z_new[bad] = ((np.log1p(raw[bad]) - mean) / std).astype(z.dtype)
inv2 = np.expm1(z_new.astype(np.float64) * std + mean)
left = ok & ~np.isclose(inv2, raw, rtol=1e-5, atol=1e-4)
print("mismatches after fix:", int(left.sum()))
if left.sum() == 0:
    np.save(zp, z_new)
    print("saved fixed", zp, "| backup:", bak)
else:
    print("NOT saved: some cells still mismatch")