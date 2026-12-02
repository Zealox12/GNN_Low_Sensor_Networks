import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("data_e/data_beijing/external/beijing")
df = pd.read_parquet(root / "beijing_34_aligned.parquet")
st = pd.read_csv(root / "stations_beijing.csv")
print("parquet columns:", list(df.columns))
print("scaler file:", json.loads((root / "scaler_train_stats_beijing.json").read_text(encoding="utf-8")))

df["station"] = df["node_idx"].map(dict(zip(st["node_idx"], st["station_key"])))
dense = "pm25_wang_interp"
for split in ["train", "validation", "test"]:
    s = df[df["split"] == split]
    v = s[dense].to_numpy(dtype=float)
    o = s.loc[s["pm25_observed_mask"] > 0, "pm25_raw"].to_numpy(dtype=float)
    print(f"{split}: dense mean {np.nanmean(v):.2f} std {np.nanstd(v):.2f} max {np.nanmax(v):.1f} "
          f"| values >1000: {int((v > 1000).sum())} | observed-only mean {np.nanmean(o):.2f} "
          f"std {np.nanstd(o):.2f} max {np.nanmax(o):.1f}")

g = df.groupby("station")[dense].agg(["max", "mean"]).sort_values("max", ascending=False)
print("\nstations by max dense PM2.5 (top 8):")
print(g.head(8).round(1).to_string())
bad = g.index[g["max"] > 1000].tolist()
print("\nstations with dense max > 1000:", bad)
tr = df[(df["split"] == "train") & (~df["station"].isin(bad))][dense].to_numpy(dtype=float)
print(f"train dense mean/std without them: {np.nanmean(tr):.2f} / {np.nanstd(tr):.2f}")