"""Exact two-dimensional state set P_T of model (2)-(5) and the window interval of Theorem 1.

A state set is a convex polygon in the (r, v) plane, vertices counter-clockwise. One day maps it by the shear
(r, v) -> (r + v, v) and adds the vertical segment [-a, a]; an accepted observation intersects it with a strip in r.
"""
import numpy as np
from numba import njit, prange

MAXV = 1024
TOL = 1e-13

@njit(cache=True)
def step(P, n, a, Q):
    """One day: Q = A P + B[-a, a]. Returns the number of vertices."""
    x0 = P[0, 0] + P[0, 1]; lo = hi = P[0, 1]; flat = True
    for i in range(1, n):
        if P[i, 0] + P[i, 1] != x0: flat = False; break
        lo = min(lo, P[i, 1]); hi = max(hi, P[i, 1])
    if flat:                                    # a point (for example rho = 0) or a segment that the shear makes vertical
        Q[0, 0] = x0; Q[0, 1] = lo - a; Q[1, 0] = x0; Q[1, 1] = hi + a
        return 2 if hi + a > lo - a else 1
    m = 0
    for i in range(n):
        j = i - 1 if i else n - 1
        k = i + 1 if i < n - 1 else 0
        # after the shear, r' = r + v
        ri = P[i, 0] + P[i, 1]
        din = ri - (P[j, 0] + P[j, 1]); dout = (P[k, 0] + P[k, 1]) - ri
        v = P[i, 1]
        if din > 0 and dout < 0:
            Q[m, 0] = ri; Q[m, 1] = v - a; m += 1; Q[m, 0] = ri; Q[m, 1] = v + a; m += 1
        elif din < 0 and dout > 0:
            Q[m, 0] = ri; Q[m, 1] = v + a; m += 1; Q[m, 0] = ri; Q[m, 1] = v - a; m += 1
        elif din > 0 or dout > 0:
            Q[m, 0] = ri; Q[m, 1] = v - a; m += 1
        elif din < 0 or dout < 0:
            Q[m, 0] = ri; Q[m, 1] = v + a; m += 1
        else:                                   # vertex inside a vertical edge
            Q[m, 0] = ri; Q[m, 1] = v - a if P[k, 1] >= v else v + a; m += 1
    return m

@njit(cache=True)
def clip(P, n, s, c, Q):
    """Intersect with s*r <= c (s = +1 or -1). Returns 0 if empty."""
    m = 0
    for i in range(n):
        k = i + 1 if i < n - 1 else 0
        fi = s * P[i, 0] - c; fk = s * P[k, 0] - c
        if fi <= 0:
            Q[m, 0] = P[i, 0]; Q[m, 1] = P[i, 1]; m += 1
        if (fi < 0 and fk > 0) or (fi > 0 and fk < 0):
            t = fi / (fi - fk)
            Q[m, 0] = s * c; Q[m, 1] = P[i, 1] + t * (P[k, 1] - P[i, 1]); m += 1
    return m

@njit(cache=True)
def state_set(t0, T, days, y, eps, rbar, vbar, a, P, Q):
    """P_T for the box |r| <= rbar, |v| <= vbar on day t0 and residual observations y (days ascending in [t0, T]).
    Returns the number of vertices in P (0 if the constraints are inconsistent)."""
    P[0, 0] = -rbar; P[0, 1] = -vbar; P[1, 0] = rbar; P[1, 1] = -vbar
    P[2, 0] = rbar; P[2, 1] = vbar; P[3, 0] = -rbar; P[3, 1] = vbar
    n = 4; j = 0; m = days.shape[0]
    while j < m and days[j] < t0: j += 1
    for d in range(t0, T + 1):
        if d > t0:
            n = step(P, n, a, Q)
            for i in range(n): P[i, 0] = Q[i, 0]; P[i, 1] = Q[i, 1]
        while j < m and days[j] == d:
            n = clip(P, n, 1.0, y[j] + eps[j], Q)
            if n == 0: return 0
            n = clip(Q, n, -1.0, -(y[j] - eps[j]), P)
            if n == 0: return 0
            j += 1
    return n

@njit(cache=True)
def extremes(P, n, k):
    """min and max of r + k v over the polygon (eq. (6))."""
    lo = np.inf; hi = -np.inf
    for i in range(n):
        f = P[i, 0] + k * P[i, 1]
        if f < lo: lo = f
        if f > hi: hi = f
    return lo, hi

@njit(cache=True)
def window(P, n, T, b, e, m, a, estar, boxed):
    """Interval over all days b..e, eq. (7); m[d - b] is the seasonal level. boxed: independent box instead of P_T."""
    L = np.inf; U = -np.inf
    r0, r1 = extremes(P, n, 0.0)
    v0 = np.inf; v1 = -np.inf
    for i in range(n):
        v0 = min(v0, P[i, 1]); v1 = max(v1, P[i, 1])
    for d in range(b, e + 1):
        k = d - T
        if boxed: lo = r0 + k * v0; hi = r1 + k * v1
        else: lo, hi = extremes(P, n, float(k))
        g = a * k * (k - 1) / 2 + estar
        L = min(L, m[d - b] + lo - g); U = max(U, m[d - b] + hi + g)
    return L, U

@njit(parallel=True, cache=True)
def forecast_all(Ts, wb, we, last, cday, cy, cq, seas, seas0, H, rbar, vbar, a, eps0, eps1, boxed, single):
    """Forecasts for all pixels and issue days.

    Ts[t] issue day; wb/we[t, h] target windows; last[t] number of composites available at Ts[t];
    cday/cy/cq[p, i] acquisition day, residual and quality (0, 1, or 2 = unusable) of composite i;
    seas[p, day - seas0] seasonal component; rbar, vbar, a, eps0, eps1 per pixel; H history length in days.
    Output [p, t, h, 0:2] = L, U; status[p, t] = 0 ok, 1 inconsistent, 2 no usable observation; age of the last one."""
    np_, nt = cy.shape[0], Ts.shape[0]
    out = np.full((np_, nt, 2, 2), np.nan); status = np.zeros((np_, nt), np.int8); age = np.full((np_, nt), -1, np.int32)
    for p in prange(np_):
        P = np.empty((MAXV, 2)); Q = np.empty((MAXV, 2))
        D = np.empty(64, np.int64); Y = np.empty(64); E = np.empty(64)
        for t in range(nt):
            T = Ts[t]; t0 = T - H; c = 0
            for i in range(max(0, last[t] - 60), last[t]):
                if cq[p, i] < 2 and cday[p, i] >= t0 and cday[p, i] <= T:
                    x = cday[p, i]; j = c        # insertion by day: adjacent composites can swap at the year end
                    while j > 0 and D[j - 1] > x: D[j] = D[j-1]; Y[j] = Y[j-1]; E[j] = E[j-1]; j -= 1
                    D[j] = x; Y[j] = cy[p, i]; E[j] = eps0[p] if cq[p, i] == 0 else eps1[p]; c += 1
            if c == 0: status[p, t] = 2; continue
            age[p, t] = T - D[c - 1]
            n = state_set(t0, T, D[:c], Y[:c], E[:c], rbar[p], vbar[p], a[p], P, Q)
            if n == 0: status[p, t] = 1; continue
            for h in range(2):
                b, e = wb[t, h], we[t, h]
                if single: b = e = (b + e) // 2
                L, U = window(P, n, T, b, e, seas[p, b - seas0:e - seas0 + 1], a[p], eps0[p], boxed)
                out[p, t, h, 0] = L; out[p, t, h, 1] = U
    return out, status, age
