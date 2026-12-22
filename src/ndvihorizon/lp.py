"""Reference solution: the full daily trajectory linear program (10), used to check the polygon recursion."""
import numpy as np
from scipy.optimize import linprog

def lp_window(t0, T, days, y, eps, rbar, vbar, a, b, e, m, estar):
    """min/max of the future composite value over all trajectories t0..e and days b..e; None if inconsistent."""
    N = e - t0 + 1                       # r_t0..r_e, v_t0..v_e  (u eliminated: v_{d+1} - v_d in [-a, a])
    Aeq = np.zeros((N - 1, 2 * N))
    for i in range(N - 1): Aeq[i, i + 1] = 1; Aeq[i, i] = -1; Aeq[i, N + i] = -1
    Aub = np.zeros((2 * (N - 1), 2 * N))
    for i in range(N - 1):
        Aub[2*i, N + i + 1] = 1; Aub[2*i, N + i] = -1; Aub[2*i + 1] = -Aub[2*i]
    bnd = [(None, None)] * (2 * N); bnd[0] = (-rbar, rbar); bnd[N] = (-vbar, vbar)
    for d, yy, ee in zip(days, y, eps):
        lo, hi = bnd[d - t0]; lo = -np.inf if lo is None else lo; hi = np.inf if hi is None else hi
        bnd[d - t0] = (max(lo, yy - ee), min(hi, yy + ee))
        if bnd[d - t0][0] > bnd[d - t0][1]: return None
    L, U = np.inf, -np.inf
    for d in range(b, e + 1):
        for s in (1, -1):
            c = np.zeros(2 * N); c[d - t0] = s
            q = linprog(c, A_ub=Aub, b_ub=np.full(2 * (N - 1), a), A_eq=Aeq, b_eq=np.zeros(N - 1), bounds=bnd, method="highs")
            if q.status == 2: return None
            assert q.status == 0, q.message
            if s == 1: L = min(L, m[d - b] + q.fun - estar)
            else: U = max(U, m[d - b] - q.fun + estar)
    return L, U
