import csv, json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("results_new")
OUT = ROOT / "figures_compare"
OUT.mkdir(parents=True, exist_ok=True)
SKIP = ("smoke", "quarantine", "results_failed", "results_replaced", "test", "figures")
ORDER = ["A", "B", "C", "D", "F"]
METEO = ["weather_lstm", "era5_oracle"]
DEFAULT_TAG = {"A": "dynamic", "B": "dynamic", "C": "dynamic",
               "D": "dynamic_srcmask", "F": "dynamic_srcmask_splitclk"}
COL = {"weather_lstm": "#1f77b4", "era5_oracle": "#ff7f0e"}

def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{p}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{p}{k}"] = float(v)
    return out

def describe(parts):
    if parts[0] == "phase3" and len(parts) >= 4:
        return parts[1], parts[2], parts[3]
    if parts[0] in ("phase2", "phase2_weather") and len(parts) >= 2:
        meteo = "weather_lstm" if parts[0] == "phase2_weather" else "era5_oracle"
        return parts[1], (parts[2] if len(parts) > 2 else "dynamic"), meteo
    return None

data = {}
for f in ROOT.rglob("metrics.json"):
    parts = f.relative_to(ROOT).parts[:-1]
    if any(s in x.lower() for x in parts for s in SKIP):
        continue
    idx = next((i for i, x in enumerate(parts) if re.fullmatch(r"seed_\d+", x)), None)
    if idx is None:
        continue
    key = describe(parts[:idx])
    if key is None:
        continue
    m = flat(json.loads(f.read_text(encoding="utf-8")))
    for k, v in m.items():
        data.setdefault(key, {}).setdefault(k, []).append(v)

def ms(key, metric):
    v = data.get(key, {}).get(metric)
    if not v:
        return np.nan, np.nan
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)

# Fig 1: A -> F progression, both weather modes
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (metric, title) in zip(axes, [("masked_mae", "Masked MAE (ug/m3)"),
                                      ("spatial_median_r2", "Spatial median R2"),
                                      ("temporal_median_r2", "Temporal median R2")]):
    w = 0.38
    for j, meteo in enumerate(METEO):
        vals = [ms((v, DEFAULT_TAG[v], meteo), metric) for v in ORDER]
        x = np.arange(len(ORDER)) + (j - 0.5) * w
        ax.bar(x, [a for a, _ in vals], w, yerr=[b for _, b in vals], capsize=3,
               label=meteo, color=COL[meteo])
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(ORDER)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
axes[0].legend()
fig.suptitle("Validation, mean ± SD over seeds (default settings per dataset)")
fig.tight_layout()
fig.savefig(OUT / "fig_progression_A_to_F.png", dpi=150)
plt.close(fig)

# Fig 2: MAE by forecast horizon
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, meteo in zip(axes, METEO):
    for v in ORDER:
        d = data.get((v, DEFAULT_TAG[v], meteo), {})
        hs = sorted((int(m.group(1)), k) for k in d
                    for m in [re.fullmatch(r"per_horizon_mae\.(\d+)h", k)] if m)
        if not hs:
            continue
        mean = [np.mean(d[k]) for _, k in hs]
        sd = [np.std(d[k], ddof=1) if len(d[k]) > 1 else 0 for _, k in hs]
        ax.errorbar([h for h, _ in hs], mean, yerr=sd, marker="o", capsize=3, label=v)
    ax.set_title(meteo)
    ax.set_xlabel("forecast horizon (h)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("MAE (ug/m3)")
axes[0].legend(title="dataset")
fig.tight_layout()
fig.savefig(OUT / "fig_horizon_mae.png", dpi=150)
plt.close(fig)

# Fig 3: every configuration found (includes No-Graph / static baselines if run)
rows = sorted(((k, *ms(k, "masked_mae")) for k in data), key=lambda r: r[1])
if rows:
    fig, ax = plt.subplots(figsize=(9, max(3, 0.32 * len(rows))))
    ax.barh([" | ".join(k) for k, _, _ in rows], [m for _, m, _ in rows],
            xerr=[s for _, _, s in rows], capsize=2)
    ax.set_xlabel("Masked MAE (ug/m3), validation")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_all_configs_mae.png", dpi=150)
    plt.close(fig)

# Fig 4: loss curves (train dashed, validation solid)
hist = ROOT / "all_epoch_history.csv"
if hist.exists():
    runs = {}
    with open(hist, encoding="utf-8-sig") as fh:   # utf-8-sig removes the PowerShell BOM
        for r in csv.DictReader(fh):
            runs[(r["variant"], r["run_tag"], r["meteo_mode"], r["seed"], int(r["epoch"]))] = r
    for meteo in METEO:
        fig, axes = plt.subplots(1, len(ORDER), figsize=(4 * len(ORDER), 3.6), sharey=False)
        for ax, v in zip(axes, ORDER):
            seeds = sorted({k[3] for k in runs
                            if k[0] == v and k[1] == DEFAULT_TAG[v] and k[2] == meteo})
            for i, s in enumerate(seeds):
                pts = sorted((k[4], float(r["train_loss"]), float(r["val_loss"]))
                             for k, r in runs.items()
                             if k[0] == v and k[1] == DEFAULT_TAG[v] and k[2] == meteo and k[3] == s)
                c = f"C{i}"
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "--", color=c, alpha=0.7)
                ax.plot([p[0] for p in pts], [p[2] for p in pts], "-", color=c, label=f"seed {s}")
            ax.set_title(f"{v} ({meteo})")
            ax.set_xlabel("epoch")
            ax.grid(alpha=0.3)
            if seeds:
                ax.legend(fontsize=7)
        axes[0].set_ylabel("loss (dashed = train, solid = val)")
        fig.tight_layout()
        fig.savefig(OUT / f"fig_loss_curves_{meteo}.png", dpi=150)
        plt.close(fig)

print("saved in", OUT)
for p in sorted(OUT.glob("*.png")):
    print(" ", p.name)