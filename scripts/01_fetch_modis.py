"""Fetch the MOD13Q1 v6.1 layers over the Aral Sea bed from the Microsoft Planetary Computer (anonymous access).

Only the window of tile h22v04 that covers the study box is read; every STRIDE-th pixel in both directions
(about 2.3 km) is kept. One small .npz per composite is written to data/raw/mod13q1/, so the run can be resumed.
The latest version of each composite goes there; superseded versions of 2021 and later go to data/raw/mod13q1_earlier/, because
they were the available ones at some issue days.  Usage: 01_fetch_modis.py 2010 2026 | 01_fetch_modis.py earlier
"""
import json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/mod13q1"; OUT.mkdir(parents=True, exist_ok=True)
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign?href="   # documented anonymous signing
BOX = (58.0, 43.4, 61.8, 46.8)          # lon/lat study box
R = 6371007.181; CELL = 231.65635826; X0 = 4447802.079066; Y0 = 5559752.598333   # tile h22v04, upper-left corner
STRIDE = 10
BANDS = {"ndvi": "250m_16_days_NDVI", "doy": "250m_16_days_composite_day_of_the_year",
         "rel": "250m_16_days_pixel_reliability", "vi": "250m_16_days_VI_Quality"}

def window():
    lat = np.radians([BOX[1], BOX[3]]); lon = np.radians([BOX[0], BOX[2]])
    xs = [R * lo * np.cos(la) for lo in lon for la in lat]
    c0, c1 = int((min(xs) - X0) / CELL), int((max(xs) - X0) / CELL) + 1
    r0, r1 = int((Y0 - R * lat[1]) / CELL), int((Y0 - R * lat[0]) / CELL) + 1
    return max(r0, 0), min(r1, 4800), max(c0, 0), min(c1, 4800)

def get(url, data=None):
    for k in range(5):
        try:
            req = urllib.request.Request(url, data, {"Content-Type": "application/json"} if data else {})
            return json.load(urllib.request.urlopen(req, timeout=60))
        except Exception:
            if k == 4: raise
            time.sleep(2 ** k)

def search(y):
    body = {"collections": ["modis-13Q1-061"], "intersects": {"type": "Point", "coordinates": [60.5, 44.25]},
            "datetime": f"{y}-01-01/{y}-12-31", "limit": 250}
    return [f for f in get(STAC, json.dumps(body).encode())["features"] if f["id"].startswith(f"MOD13Q1.A{y}") and ".h22v04." in f["id"]]

r0, r1, c0, c1 = window()
rows = np.arange(r0 + STRIDE // 2, r1, STRIDE); cols = np.arange(c0 + STRIDE // 2, c1, STRIDE)

def one(args):
    f, tok, *folder = args; name = f["id"].split(".")[1]
    out = folder[0] / (f["id"].split(".")[1] + "_" + f["id"].split(".")[4] + ".npz") if folder else OUT / f"{name}.npz"
    if out.exists(): return name
    d = {}
    for k, b in BANDS.items():
        for t in range(5):
            try:
                with rasterio.open(f["assets"][b]["href"] + "?" + tok) as s:
                    a = s.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
                break
            except Exception:
                if t == 4: raise
                time.sleep(2 ** t)
        d[k] = a[np.ix_(rows - r0, cols - c0)]
    np.savez_compressed(out, id=f["id"], start=f["properties"]["start_datetime"][:10], end=f["properties"]["end_datetime"][:10], **d)
    return name

def token(f): return get(SIGN + urllib.parse.quote(f["assets"][BANDS["ndvi"]]["href"], safe=""))["href"].split("?", 1)[1]

if __name__ == "__main__" and sys.argv[1] == "earlier":
    E = OUT.parent / "mod13q1_earlier"; E.mkdir(exist_ok=True); used = set(json.load(open(OUT.parent / "items_2010_2026.json"))); fs = {f["id"]: f for y in range(2021, 2027) for f in search(y)}
    latest = {i.split(".")[1]: i for i in used}; fs = [f for i, f in sorted(fs.items()) if i not in used and i < latest.get(i.split(".")[1], "")]; tok = token(fs[0])
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff"), ThreadPoolExecutor(8) as ex:
        list(ex.map(one, [(f, tok, E) for f in fs]))
    print(len(fs), "superseded versions:", *[f["id"] for f in fs])
elif __name__ == "__main__":
    y0, y1 = int(sys.argv[1]), int(sys.argv[2]); limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    np.savez(OUT.parent / "grid.npz", rows=rows, cols=cols)
    best = {}
    for y in range(y0, y1 + 1):
        for f in search(y):   # keep the latest reprocessing of each composite
            n = f["id"].split(".")[1]
            if n not in best or f["id"] > best[n]["id"]: best[n] = f
    fs = [best[k] for k in sorted(best)][:limit]
    tok = token(fs[0])   # valid for the whole container
    json.dump([f["id"] for f in fs], open(OUT.parent / f"items_{y0}_{y1}.json", "w"), indent=0)
    print(len(fs), "items; window", (r0, r1, c0, c1), "grid", len(rows), "x", len(cols), flush=True)
    t = time.time()
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff", GDAL_HTTP_MAX_RETRY=4, GDAL_HTTP_TIMEOUT=60), ThreadPoolExecutor(12) as ex:
        for i, n in enumerate(ex.map(one, [(f, tok) for f in fs])):
            if i % 20 == 0: print(n, round(time.time() - t), "s", flush=True)
    print("done", round(time.time() - t), "s")
