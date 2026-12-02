import json, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
for f in sorted(root.rglob("*")):
    if not f.is_file():
        continue
    rel = f.relative_to(root)
    if f.suffix == ".npy":
        a = np.load(f, mmap_mode="r")
        print(f"{rel}\t{a.shape}\t{a.dtype}")
    elif f.suffix == ".json":
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
            keys = list(j.keys()) if isinstance(j, dict) else f"list[{len(j)}]"
            print(f"{rel}\tJSON keys: {keys}")
        except Exception as e:
            print(f"{rel}\tunreadable JSON: {e!r}")
    elif f.suffix in (".csv", ".txt", ".md"):
        print(f"{rel}\t{f.stat().st_size / 1024:.0f} KB")