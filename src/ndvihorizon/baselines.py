"""Baselines: persistence, seasonal profile, Kalman filter, conformalized quantile gradient boosting.
All see the same information set and get 90 % intervals calibrated per target window on the calibration years."""
import numpy as np
from numba import njit, prange
from sklearn.ensemble import HistGradientBoostingRegressor as HGB

def cq(score, cover=.9):
    s = np.sort(score); n = len(s); return s[min(n - 1, int(np.ceil((n + 1) * cover)) - 1)]

def history(S, n=3):
    """Last n usable observations before each issue day: value, residual, age, quality [p, t, n]."""
    P, N = S.q.shape[0], len(S.T); V, R, A, Q = (np.full((P, N, n), np.nan) for _ in range(4))
    for t in range(N):
        L = S.last[t]; day, y, res, q = S.at(t)
        for k in range(L - 1, max(-1, L - 24), -1):
            use = q[:, k] < 2; slot = np.isnan(V[:, t]).argmax(1); free = np.isnan(V[:, t]).any(1) & use; i = np.nonzero(free)[0]
            V[i, t, slot[i]] = y[i, k]; R[i, t, slot[i]] = res[i, k]; A[i, t, slot[i]] = S.T[t] - day[i, k]; Q[i, t, slot[i]] = q[i, k]
    return V, R, A, Q

def middle(S):
    d = (S.wb + S.we) // 2; return np.stack([S.seas[:, d[:, h] - S.seas0] for h in range(2)], -1)

def conformal(S, C, sd_options):
    """Symmetric interval C -+ q*sd, q per window from the calibration years; the sd option with the smaller mean width."""
    out = np.full(C.shape + (2,), np.nan); pick = []
    for h in range(2):
        best = None
        for name, sd in sd_options.items():
            w = np.broadcast_to(sd if sd.ndim == 2 else sd[..., h], C.shape[:2]); y = S.y[:, S.cal, h]; m = np.isfinite(y) & np.isfinite(C[:, S.cal, h])
            q = cq(np.abs(y - C[:, S.cal, h])[m] / w[:, S.cal][m]); mw = q * w[:, S.cal][m].mean()
            if best is None or mw < best[0]: best = (mw, name, q, w)
        pick.append(best[1]); out[:, :, h, 0] = C[:, :, h] - best[2] * best[3]; out[:, :, h, 1] = C[:, :, h] + best[2] * best[3]
    return out, pick

@njit(parallel=True, cache=True)
def kalman_all(Ts, mid, last, cday, res, q, s, sa, s0, ratio, span):
    np_, nt = res.shape[0], Ts.shape[0]; C = np.zeros((np_, nt, 2)); V = np.zeros((np_, nt, 2))
    for p in prange(np_):
        for t in range(nt):
            T = Ts[t]; x0 = 0.; x1 = 0.; a = s[p]**2; b = 0.; c = (s[p]/16)**2; Q = (sa*s[p])**2; d = T - span
            i0 = max(0, last[t] - 40)
            for i in range(i0, last[t]):
                if q[p, i] >= 2 or cday[p, i] < d: continue
                while d < cday[p, i]:
                    x0 += x1; a, b, c = a + 2*b + c, b + c, c + Q; d += 1
                R = (s0*s[p]*(1. if q[p, i] == 0 else ratio))**2; K0 = a/(a+R); K1 = b/(a+R); e = res[p, i] - x0
                x0 += K0*e; x1 += K1*e; a, b, c = (1-K0)*a, (1-K0)*b, c - K1*b
            for h in range(2):
                while d < mid[t, h]:
                    x0 += x1; a, b, c = a + 2*b + c, b + c, c + Q; d += 1
                C[p, t, h] = x0; V[p, t, h] = a + (s0*s[p])**2
    return C, V

def kalman(S, seasons):
    """Local linear trend of the residual; season, noise levels and unit chosen by the calibrated mean width."""
    best = None; mid = (S.wb + S.we) // 2
    for K, lam in seasons:
        S.set_season(K, lam); m = middle(S)
        for unit in ("scaled", "step", "global"):
            for sa in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
                for s0 in (.2, .5, 1., 2.):
                    for r in (1., 2., 3.):
                        C, V = kalman_all(S.T, mid, S.last, S.day.astype(np.int64), S.res, S.q, S.units[unit], sa, s0, r, 365); w = 0; key = (unit, sa, s0, r)
                        for h in range(2):
                            y = S.y[:, S.cal, h]; g = np.isfinite(y); sd = np.sqrt(V[:, S.cal, h][g]); w += cq(np.abs(y - m[:, S.cal, h] - C[:, S.cal, h])[g] / sd) * sd.mean()
                        if best is None or w < best[0]: best = (w, (K, lam, *key), m + C, V)
    S.set_season(*best[1][:2]); m = middle(S); unit, *par = best[1][2:]
    for t in S.asof:                                    # selection uses the calibration years only; replace the affected test days
        d, _, r, q = S.at(t); C, V = kalman_all(S.T[t:t+1], mid[t:t+1], S.last[t:t+1], d.astype(np.int64), r, q, S.units[unit], *par, 365); best[2][:, t] = m[:, t] + C[:, 0]; best[3][:, t] = V[:, 0]
    o, _ = conformal(S, best[2], dict(kf=np.sqrt(best[3]))); return o, best[1]

def boosting(S, seasons, seed=0):
    P, N = S.y.shape[:2]; ang = 2*np.pi*S.T/365.2425; out = np.full((P, N, 2, 2), np.nan); C = np.full((P, N, 2), np.nan); info = []
    full = lambda v: np.broadcast_to(v, (P, N))
    for h in range(2):
        best = None
        for K, lam in seasons:
            S.set_season(K, lam); m = middle(S); V, R, A, Q = history(S)
            X = np.stack([*[R[..., k] for k in range(3)], *[A[..., k] for k in range(3)], Q[..., 0], m[..., h], full(np.sin(ang)), full(np.cos(ang)), full(S.s[:, None]), full(S.units["step"][:, None]), full(S.p95[:, None])], -1)
            Y = S.y[..., h] - m[..., h]; g = np.isfinite(Y); a = g & S.trn; c = g & S.cal
            for leaf in (100, 400):
                for it in (100, 300):
                    f = [HGB(loss="quantile", quantile=u, max_iter=it, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=leaf, random_state=seed).fit(X[a], Y[a]) for u in (.05, .5, .95)]
                    l, u = f[0].predict(X[c]), f[2].predict(X[c]); q = cq(np.maximum(l - Y[c], Y[c] - u)); w = np.maximum(u - l + 2*q, 0).mean()
                    if best is None or w < best[0]: best = (w, f, q, (K, lam, leaf, it), X.reshape(-1, X.shape[-1]), m[..., h])
        l, c5, u = (k.predict(best[4]).reshape(P, N) for k in best[1]); mh = best[5]
        lo = mh + l - best[2]; hi = mh + u + best[2]; mid = (lo + hi)/2
        out[..., h, 0] = np.minimum(lo, mid); out[..., h, 1] = np.maximum(hi, mid); C[..., h] = mh + c5; info.append(best[3])
    return out, C, info
