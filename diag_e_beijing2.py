import numpy as np
import pandas as pd
from pathlib import Path

root = Path("data_e/data_beijing/external/beijing")
df = pd.read_parquet(root / "beijing_34_aligned.parquet")
print("shape:", df.shape)
print("dtypes:", {c: str(df[c].dtype) for c in ["timestamp_utc", "node_idx", "split"]})
print("split values:", df["split"].value_counts(dropna=False).to_dict())
print("unique timestamps:", df["timestamp_utc"].nunique(), "| unique nodes:", df["node_idx"].nunique())
print("duplicate (timestamp, node):", int(df.duplicated(["timestamp_utc", "node_idx"]).sum()))
print("row order is time-major:", bool(df["timestamp_utc"].is_monotonic_increasing))

per_t = df.groupby("timestamp_utc")["split"].nunique()
print("timestamps with more than one split label:", int((per_t > 1).sum()))

s = df.groupby("timestamp_utc")["split"].first().sort_index()
runs = (s != s.shift()).cumsum()
print("\nsplit runs along time (label, first, last, hours):")
for _, g in s.groupby(runs):
    print("  ", g.iloc[0], "|", g.index[0], "|", g.index[-1], "|", len(g))

steps = s.index.to_series().diff().dropna().value_counts()
print("\ntime step sizes:", steps.to_dict())
print("expected from handoff: train 6637, validation 1422, test 1423; train ends 2017-10-05 02:00 UTC")

st = pd.read_csv(root / "stations_beijing.csv")
print("\nstation node_idx in stations csv matches parquet:",
      sorted(st["node_idx"]) == sorted(df["node_idx"].unique()))