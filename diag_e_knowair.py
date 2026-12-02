import json, numpy as np
from pathlib import Path
for tag in ["knowair_cone90", "knowair_cone45"]:
    b = Path("data_e/built") / tag
    print("=====", tag)
    if not b.exists(): print("missing"); continue
    for f in ["build_report.json", "scaler_stats.json", "metadata.json"]:
        p = b / f
        if p.exists():
            s = json.dumps(json.load(open(p)), indent=1)
            print(f"--- {f}\n{s[:1500]}")
    for sp in ["train", "val", "test"]:
        d = b / sp
        if not d.exists(): d = b / ("validation" if sp == "val" else sp)
        if not d.exists(): print(sp, "missing"); continue
        X = np.load(d / "X_features.npy", mmap_mode="r")
        st = np.load(d / "sample_start_indices.npy")
        G = np.load(d / "Wind_Graphs.npy", mmap_mode="r")
        print(f"{sp}: X{X.shape} windows={len(st)} graphs{G.shape} {G.dtype} edges/step={float(G[:50].sum(axis=(1,2)).mean()):.0f}")
        if sp == "train":
            Xa = np.asarray(X)
            m = Xa.reshape(-1, Xa.shape[-1]).mean(0); s = Xa.reshape(-1, Xa.shape[-1]).std(0)
            print("train per-channel mean:", np.round(m, 3))
            print("train per-channel std :", np.round(s, 3))
            print("PER-CHANNEL OK" if np.abs(m).max() < 0.05 and np.abs(s - 1).max() < 0.05 else "WARNING: channels are NOT each ~N(0,1)")
        else:
            print("max sample start:", st.max(), "(must keep window inside the split)")