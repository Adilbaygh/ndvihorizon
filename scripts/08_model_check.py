"""Independent check: the forecasts of the project against the equations of the paper.

Nothing from src/ndvihorizon is used except data.load (raw records and quality classes). Everything else is written again from the
text of the paper: pixel rules (Section 2.1), information set (1), seasonal level (3), bounds (2), (4), and, instead of the
polygon recursion, a linear program over the complete trajectory from day T - H to the target day, solved for every day of a window.
"""
import json, sys, time
from datetime import date
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from ndvihorizon.data import load
th = json.load(open(ROOT / "results/tables/theta_main.json"))["theta"]; F = np.load(ROOT / "data/processed/forecasts.npz"); D = load(); t0 = time.time()
dn = lambda *a: (date(*a) - date(2010, 1, 1)).days
y, day, q, start, end = D["ndvi"], D["day"], D["q"], D["start"], D["end"]; train = start < dn(2019, 1, 1); good = (q == 0) & train
# Section 2.1: study pixels
p95 = np.array([np.quantile(v[g], .95) if g.any() else -1 for v, g in zip(y, good)])
keep = (D["land"][:, train].mean(1) >= .99) & (good.sum(1) >= 40) & (p95 >= .10); y, day, q, good = y[keep], day[keep], q[keep], good[keep]
assert keep.sum() == len(F["s"]) and np.allclose(D["lat"][keep], F["lat"]); n = len(y)
# (3): ridge on harmonics, no penalty on beta_0; residuals, scale, rho
K, lam, H, nu = th["K"], th["lam"], th["H"], th["nu"]
X = lambda d: np.column_stack([np.ones(len(d))] + [f(2 * np.pi * j * np.asarray(d) / 365.2425) for j in range(1, K + 1) for f in (np.cos, np.sin)])
coef = np.empty((n, 2 * K + 1)); sd = np.empty(n); rho = np.empty(n)
for p in range(n):
    A = X(day[p, good[p]]); Z = np.vstack([A, np.sqrt(lam) * np.eye(2 * K + 1)[1:]]); coef[p] = np.linalg.lstsq(Z, np.r_[y[p, good[p]], np.zeros(2 * K)], rcond=None)[0]
    e = y[p, good[p]] - A @ coef[p]; sd[p] = e.std(); rho[p] = np.abs(e).max()
scale = np.median(np.maximum(sd, .003)); assert th["mode"] == "global"
a, e0 = th["m"] * th["a"] * scale, th["m"] * th["eps0"] * scale; e1 = e0 * th["ratio"]; print(f"eps0 {e0:.4f}, eps1 {e1:.4f}, a {a:.2e}")

# versions of the files: at a test issue day only those produced by then count; a superseded version replaces the archived one
def known(p, T):
    d, v, c = day[p].copy(), y[p].copy(), q[p].copy()
    for i in np.nonzero((end + 8 <= T) & (D["made"] > T))[0]:
        old = sorted((e for e in D["earlier"] if e["start"] == start[i] and e["made"] <= T), key=lambda e: e["made"])
        if old: d[i], v[i], c[i] = (old[-1][k][keep][p] for k in ("day", "ndvi", "q"))
        else: c[i] = 2
    return d, v, c

def lp(p, T, days):
    """Smallest and largest admissible value over the window days, or None (no observation) or 'empty'. Unknowns: r, v at T - H and u."""
    dp, yp, qp = known(p, T); use = (end + 8 <= T) & (qp < 2) & (dp >= T - H) & (dp <= T)
    if not use.any(): return None
    m = max(days) - (T - H); row = lambda k: np.r_[1., k, [max(0, k - 1 - j) for j in range(m)]]      # r on day T - H + k
    G, h = [], []
    for i in np.nonzero(use)[0]:
        z = row(dp[i] - (T - H)); r = yp[i] - (X([dp[i]]) @ coef[p])[0]; e = e0 if qp[i] == 0 else e1; G += [z, -z]; h += [r + e, e - r]
    B = [(-rho[p], rho[p]), (-rho[p] / nu, rho[p] / nu)] + [(-1, 1)] * m; C = np.r_[1., 1., np.full(m, a)]          # u scaled by a
    L, U = np.inf, -np.inf
    for d in days:
        c = row(d - (T - H)) * C; s = [linprog(k * c, np.array(G) * C, h, bounds=B, method="highs", options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)) for k in (1, -1)]
        if s[0].status == 2: return "empty"
        lev = (X([d]) @ coef[p])[0]; L = min(L, lev + s[0].fun - e0); U = max(U, lev - s[1].fun + e0)
    return L, U

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0); test = np.nonzero(F["year"] >= 2022)[0]; worst = 0; cnt = dict(interval=0, empty=0, none=0); bad = 0
bucket = [rng.permutation(np.argwhere(F["st"][:, test] == s))[:k] for s, k in ((0, 400), (1, 100), (2, 100))]
late = [j for j, t in enumerate(test) if ((end + 8 <= F["T"][t]) & (end + 60 > F["T"][t]) & (D["made"] > F["T"][t])).any()]; bucket.append([(p, j) for j in late for p in rng.permutation(n)[:25]])   # days with a late file
for p, j in np.concatenate(bucket):
    t = test[j]; T = int(F["T"][t]); hh = int(rng.integers(2)); w = int(F["wb"][t, hh]); assert F["wb"][t, 0] == T + 1
    r = lp(p, T, range(w, w + 16)); s = F["st"][p, t]
    if r is None: cnt["none"] += 1; bad += s != 2
    elif r == "empty": cnt["empty"] += 1; bad += s != 1
    else: cnt["interval"] += 1; bad += s != 0; worst = max(worst, np.abs(np.array(r) - F["o"][p, t, hh]).max()) if s == 0 else worst
print(len(late), "issue days with a file produced later;", cnt, "status mismatches", bad, "largest difference of L, U", worst, f"{time.time() - t0:.0f} s"); sys.exit(bool(bad or worst > 1e-6))
