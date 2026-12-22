"""Time between the end of a MOD13Q1 composite and the production of its file (item identifiers, h22v04)."""
import importlib.util, json, re
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("f", ROOT / "scripts/01_fetch_modis.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
out = {}
for y in range(2021, 2027):
    v, ids = [], []
    for f in m.search(y):
        if f["id"].split(".")[1][1:5] != str(y): continue          # a period that crosses the year end belongs to its start year
        ids.append(f["id"])
        p = datetime.strptime(f["id"].split(".")[4][:13], "%Y%j%H%M%S")
        v.append((p - datetime.fromisoformat(f["properties"]["end_datetime"][:10]) - timedelta(days=1)).total_seconds() / 86400)
    out[y] = dict(n=len(v), periods=len({i.split(".")[1] for i in ids}), median=float(np.median(v)), min=min(v), max=max(v), within15=int(sum(x <= 15 for x in v)))
    print(y, out[y])
json.dump(out, open(ROOT / "results/tables/production_delay.json", "w"), indent=1)
