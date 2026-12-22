"""Seasonal level (3): ridge regression on harmonics of the actual acquisition day, training period only."""
import numpy as np
P = 365.2425

def basis(d, K):
    d = np.asarray(d, float); w = 2 * np.pi * d / P
    return np.stack([np.ones_like(d)] + [f(k * w) for k in range(1, K + 1) for f in (np.cos, np.sin)], -1)

def fit(day, y, use, K, lam):
    """Coefficients per pixel; use[p, i] marks good training observations."""
    n, p = day.shape[0], 2 * K + 1; B = np.zeros((n, p)); pen = lam * np.diag([0.] + [1.] * (p - 1))
    for i in range(n):
        X = basis(day[i, use[i]], K); B[i] = np.linalg.solve(X.T @ X + pen + 1e-10 * np.eye(p), X.T @ y[i, use[i]])
    return B

def evaluate(B, days):
    """days: 1-D common days -> [pixel, day], or [pixel, i] -> [pixel, i]."""
    K = (B.shape[1] - 1) // 2; X = basis(days, K)
    return B @ X.T if np.ndim(days) == 1 else np.einsum("pik,pk->pi", X, B)
