"""Assemble the per-composite files into arrays with actual acquisition days and quality classes."""
import json
from datetime import date
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EPOCH = date(2010, 1, 1).toordinal()

def quality(ndvi, doy, rel, vi):
    """0 = good; 1 = marginal that passes the additional VI Quality checks; 2 = unusable.
    VI Quality bits: 0-1 MODLAND, 2-5 usefulness, 6-7 aerosol, 8 adjacent cloud, 10 mixed cloud, 11-13 land/water,
    14 snow/ice, 15 shadow."""
    vi = vi.astype(np.uint16)
    bad = (ndvi < -2000) | (ndvi > 10000) | (doy < 1) | (doy > 366) | ((vi >> 14) & 3 != 0) | ((vi >> 10) & 1 != 0)
    use = (vi >> 2) & 15
    marg = (rel == 1) & ((vi >> 8) & 1 == 0) & (use <= 7)
    return np.where(bad, 2, np.where(rel == 0, 0, np.where(marg, 1, 2))).astype(np.int8)

def read(f, sea):
    """One file: start, end, production day (UTC, from the file name), NDVI, acquisition day, quality, land flag at the sea-bed points."""
    z = np.load(f); s = date.fromisoformat(str(z["start"])); e = date.fromisoformat(str(z["end"])); p = str(z["id"]).split(".")[4]
    n, d, r, v = (z[k][sea] for k in ("ndvi", "doy", "rel", "vi"))
    y = np.where(d >= s.timetuple().tm_yday, s.year, s.year + 1)       # days 1-3 of a period 353 belong to the next year
    jan1 = np.array([date(k, 1, 1).toordinal() for k in range(s.year, s.year + 2)])
    t = jan1[y - s.year] + d.astype(int) - 1 - EPOCH
    q = quality(n, d, r, v); s0, e0 = s.toordinal() - EPOCH, e.toordinal() - EPOCH
    q[(t < s0) | (t > e0)] = 2
    return dict(start=s0, end=e0, made=day(int(p[:4])) + int(p[4:7]) - 1, ndvi=n * 1e-4, day=t, q=q, land=(v.astype(np.uint16) >> 11) & 7 == 1)

def load():
    """dict: start, end, made (day numbers), ndvi, day, q, land [pixel, composite] for the former sea bed; lat, lon, z, row, col;
    earlier: superseded versions of single composites."""
    dem = np.load(ROOT / "data/raw/dem.npz"); sea = dem["sea"]; R = ROOT / "data/raw"
    C = [read(f, sea) for f in sorted((R / "mod13q1").glob("A*.npz"))]
    out = {k: np.stack([c[k] for c in C], 1) for k in ("ndvi", "day", "q", "land")}
    i, j = np.nonzero(sea)
    return dict(out, **{k: np.array([c[k] for c in C]) for k in ("start", "end", "made")}, earlier=[read(f, sea) for f in sorted((R / "mod13q1_earlier").glob("A*.npz"))],
                lat=dem["lat"][sea], lon=dem["lon"][sea], z=dem["z"][sea], row=i, col=j)

def day(y, m=1, d=1): return date(y, m, d).toordinal() - EPOCH
