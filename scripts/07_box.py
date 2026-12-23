"""How much does the joint level-slope set matter? Polygon against (i) the bounding box of the same final set and
(ii) a box recursion that carries level and slope intervals separately. Main parameters and looser slope priors, test years."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from numba import njit, prange
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ndvihorizon.study import Study, scores
from ndvihorizon.data import ROOT
OUT = ROOT / "results/tables"; th = json.load(open(OUT / "theta_main.json"))["theta"]

@njit(parallel=True, cache=True)
def box_recursion(Ts, wb, last, cday, cy, cq, seas, seas0, H, rbar, vbar, a, e0, e1):
    """r and v intervals propagated separately; an observation clips r only."""
    n, nt = cy.shape[0], Ts.shape[0]; out = np.full((n, nt, 2, 2), np.nan)
    for p in prange(n):
        for t in range(nt):
            T = Ts[t]; t0 = T - H; r0, r1, v0, v1 = -rbar[p], rbar[p], -vbar[p], vbar[p]; ok = True
            for d in range(t0, T + 1):
                if d > t0: r0 += v0 - 0.; r1 += v1; v0 -= a[p]; v1 += a[p]
                for i in range(max(0, last[t] - 60), last[t]):
                    if cq[p, i] < 2 and cday[p, i] == d:
                        e = e0[p] if cq[p, i] == 0 else e1[p]; r0 = max(r0, cy[p, i] - e); r1 = min(r1, cy[p, i] + e)
                if r0 > r1: ok = False; break
            if not ok: continue
            for h in range(2):
                L, U = np.inf, -np.inf
                for d in range(wb[t, h], wb[t, h] + 16):
                    k = d - T; g = a[p] * k * (k - 1) / 2 + e0[p]; m = seas[p, d - seas0]
                    L = min(L, m + r0 + k * v0 - g); U = max(U, m + r1 + k * v1 + g)
                out[p, t, h, 0] = L; out[p, t, h, 1] = U
    return out

S = Study(); T = S.test; rows = []
for nu in (th["nu"], 400, 100, 30, 10):
    q = dict(th, nu=nu); p = S.params(q); o, st, _ = S.forecast(q, T); b, _, _ = S.forecast(q, T, boxed=True)
    rec = lambda t, d, x, c: box_recursion(S.T[t], S.wb[t], S.last[t], d.astype(np.int64), x, c, S.seas, S.seas0, p["H"], S.rbar, p["vbar"], p["a"], p["eps0"], p["eps1"])
    r = rec(T, S.day, S.res, S.q); ts = np.nonzero(T)[0]
    for k in S.asof: d, _, x, c = S.at(k); r[:, ts == k] = rec(np.array([k]), d, x, c)
    for h in range(2):
        y = S.y[:, T, h]; g = np.isfinite(y) & (st == 0); w = lambda x: (x[..., h, 1] - x[..., h, 0])[g]
        rows.append(dict(nu=nu, window=h + 1, n=int(g.sum()), MPIW=w(o).mean(), MPIW_box=w(b).mean(), MPIW_recursion=w(r).mean(), share_box_wider=(w(b) - w(o) > 1e-9).mean(), max_box_excess=(w(b) - w(o)).max(),
                         share_rec_wider=(w(r) - w(o) > 1e-9).mean(), min_rec_excess=(w(r) - w(o)).min(), inconsistent=float((st[np.isfinite(y)] == 1).mean()), PICP=scores(y[g], o[..., h, 0][g], o[..., h, 1][g])["PICP"]))
D = pd.DataFrame(rows); D.to_csv(OUT / "box.csv", index=False); print(D.round(5).to_string())
