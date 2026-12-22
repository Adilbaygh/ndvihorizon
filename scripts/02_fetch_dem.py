"""Copernicus DEM GLO-90 heights at the sampled MODIS pixel centres; former sea bed = connected area at or below 53 m."""
import importlib.util, json, urllib.parse
from pathlib import Path
import numpy as np, rasterio
from scipy import ndimage
ROOT = Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("f", ROOT / "scripts/01_fetch_modis.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
g = np.load(ROOT / "data/raw/grid.npz"); rr, cc = np.meshgrid(g["rows"], g["cols"], indexing="ij")
y = m.Y0 - (rr + .5) * m.CELL; x = m.X0 + (cc + .5) * m.CELL
lat = np.degrees(y / m.R); lon = np.degrees(x / m.R / np.cos(np.radians(lat)))
body = {"collections": ["cop-dem-glo-90"], "bbox": [float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())], "limit": 200}
fs = m.get(m.STAC, json.dumps(body).encode())["features"]
h = fs[0]["assets"]["data"]["href"]; tok = m.get(m.SIGN + urllib.parse.quote(h, safe=""))["href"].split("?", 1)[1]
z = np.full(lat.shape, np.nan)
for f in fs:
    with rasterio.open(f["assets"]["data"]["href"] + "?" + tok) as d:
        b = d.bounds; k = (lon >= b.left) & (lon < b.right) & (lat > b.bottom) & (lat <= b.top)
        if not k.any(): continue
        a = d.read(1); i = ((b.top - lat[k]) / d.res[1]).astype(int).clip(0, d.height - 1); j = ((lon[k] - b.left) / d.res[0]).astype(int).clip(0, d.width - 1)
        z[k] = a[i, j]
low = np.nan_to_num(z, nan=99) <= 53.0
lab, n = ndimage.label(low); size = np.bincount(lab.ravel()); size[0] = 0
sea = lab == size.argmax()
np.savez_compressed(ROOT / "data/raw/dem.npz", lat=lat, lon=lon, z=z, sea=sea)
print(len(fs), "DEM tiles; <=53 m:", low.sum(), "largest component:", sea.sum(), "of", sea.size, "nan", np.isnan(z).sum())
for r in range(0, sea.shape[0], 3): print("".join("#" if v else ("." if l else " ") for v, l in zip(sea[r, ::2], low[r, ::2])))
