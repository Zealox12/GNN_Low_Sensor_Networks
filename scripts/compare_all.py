import csv, json, re
from pathlib import Path
import numpy as np

ROOT = Path("results_new")
SKIP = ("smoke", "quarantine", "results_failed", "results_replaced", "test")
HEAD = ["masked_mae", "masked_rmse", "nmae", "smape", "ioa", "overall_r2",
        "spatial_median_r2", "temporal_median_r2", "mae_gt35", "mae_gtp90", "valid_cells"]

def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{p}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{p}{k}"] = float(v)
    return out

groups = {}
for f in ROOT.rglob("metrics.json"):
    parts = f.relative_to(ROOT).parts[:-1]
    if any(s in x.lower() for x in parts for s in SKIP):
        continue
    idx = next((i for i, x in enumerate(parts) if re.fullmatch(r"seed_\d+", x)), None)
    if idx is None:
        continue
    key = "/".join(parts[:idx])
    groups.setdefault(key, {})[parts[idx]] = flat(json.loads(f.read_text(encoding="utf-8")))

long_rows, wide_rows, warnings = [], [], []
for key, seeds in sorted(groups.items()):
    names = sorted({k for m in seeds.values() for k in m})
    stat = {}
    for n in names:
        v = [m[n] for m in seeds.values() if n in m]
        sd = float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
        stat[n] = (float(np.mean(v)), sd)
        long_rows.append({"config": key, "metric": n, "n_seeds": len(v),
                          "mean": stat[n][0], "sd": sd, "text": f"{stat[n][0]:.3f} ± {sd:.3f}"})
    row = {"config": key, "n_seeds": len(seeds)}
    for h in HEAD:
        row[h] = f"{stat[h][0]:.3f} ± {stat[h][1]:.3f}" if h in stat else ""
    wide_rows.append(row)
    if len(seeds) != 3:
        warnings.append(f"{key}: {len(seeds)} seeds {sorted(seeds)}")
    vc = {m.get("valid_cells") for m in seeds.values()}
    if len(vc) > 1:
        warnings.append(f"{key}: valid_cells differ across seeds {vc}")

cells = {r["config"]: r["mean"] for r in long_rows if r["metric"] == "valid_cells"}
if len(set(cells.values())) > 1:
    warnings.append(f"valid_cells differ across configs: {sorted(set(cells.values()))}")

def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

write(ROOT / "compare_all_headline.csv", wide_rows)
write(ROOT / "compare_all_every_metric.csv", long_rows)
for r in wide_rows:
    print(f"{r['config']:60s} seeds={r['n_seeds']} MAE={r['masked_mae']} "
          f"spatialR2={r['spatial_median_r2']} temporalR2={r['temporal_median_r2']}")
print("\nWARNINGS:" if warnings else "\nno warnings")
for w in warnings:
    print(" -", w)
print("\nsaved", ROOT / "compare_all_headline.csv", "and", ROOT / "compare_all_every_metric.csv")