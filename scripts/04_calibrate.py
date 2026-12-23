"""Parameter choice (11) on the calibration years only. Usage: 04_calibrate.py main|noq|middle|delay0|constant"""
import sys, json, time, os
from pathlib import Path
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ndvihorizon.study import Study, scores, CFG
from ndvihorizon.data import ROOT

tag = sys.argv[1]; g = CFG["grid"]; sel = CFG["select"]; t0 = time.time(); seen = {}
S = Study(date="middle") if tag == "middle" else Study(delay=0) if tag == "delay0" else Study()
opts = {k: g[k] for k in ("season", "mode", "a", "eps0", "ratio", "H", "nu", "m")}
if tag == "noq": opts["ratio"] = [1.0]
if tag == "constant": opts["a"] = [0.0]; opts["nu"] = [1e12]     # residual without slope: constant over the history and the windows
y = S.y[:, S.cal]; ev = np.isfinite(y); has = ev.any(2)

def run(c):
    key = json.dumps(c, sort_keys=True)
    if key in seen: return seen[key]
    th = {k: v for k, v in c.items() if k != "season"}; th["K"], th["lam"] = c["season"]
    o, st, _ = S.forecast(th, S.cal); r = dict(th, V=(st == 1)[has].mean(), none=(st == 2)[has].mean())
    for h in range(2):
        m = ev[:, :, h] & (st == 0); s = scores(y[:, :, h][m], o[:, :, h, 0][m], o[:, :, h, 1][m]) if m.any() else dict(PICP=0, MPIW=9, MAE=9, IS=9)
        for k in ("PICP", "MPIW", "MAE", "IS"): r[f"{k}{h+1}"] = s[k]
    r["MPIW"] = (r["MPIW1"] + r["MPIW2"]) / 2; short = max(0, sel["coverage"] - min(r["PICP1"], r["PICP2"])) + max(0, r["V"] - sel["max_inconsistent"])
    r["ok"] = short == 0; r["objective"] = r["MPIW"] + 10 * short; seen[key] = r; return r

rng = np.random.default_rng(1); pts = []
for se in opts["season"]:                       # grouped by season so that the fit is reused
    for _ in range(g["random"] // len(opts["season"])):
        pts.append({"season": se, **{k: v[rng.integers(len(v))] for k, v in opts.items() if k != "season"}})
sc = sorted(((run(c)["objective"], i) for i, c in enumerate(pts)))
print(tag, "random search", len(seen), round(time.time() - t0), "s", flush=True)
opts["m"] = [1.0] + g["multiplier"]; done = []
for _, i in sc[:5]:
    c = dict(pts[i]); best = run(c)["objective"]; moved = True
    while moved:
        moved = False
        for k in opts:
            for v in opts[k]:
                n = run({**c, k: v})["objective"]
                if n < best - 1e-12: best, c, moved = n, {**c, k: v}, True
    done.append(run(c))
b = min((r for r in seen.values() if r["ok"]), key=lambda r: r["MPIW"])
T = pd.DataFrame(seen.values()); T.to_csv(ROOT / f"results/tables/calibration_{tag}.csv", index=False)
print(pd.DataFrame(done).round(4).to_string()); print("chosen", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in b.items()})
clean = {k: (v.item() if hasattr(v, "item") else v) for k, v in b.items()}
json.dump(dict(theta=clean, evaluated=len(seen), feasible=int(T.ok.sum()), season_cv=S.season_cv, K0=S.K0, lam0=S.lam0, counts=S.counts), open(ROOT / f"results/tables/theta_{tag}.json", "w"), indent=1)
print(tag, "time", round(time.time() - t0), "s")
