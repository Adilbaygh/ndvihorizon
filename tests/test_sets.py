import numpy as np, pytest
from ndvihorizon import sets, lp

def polygon(t0, T, D, Y, E, rbar, vbar, a):
    P = np.empty((sets.MAXV, 2)); Q = np.empty((sets.MAXV, 2))
    n = sets.state_set(t0, T, np.array(D, np.int64), np.array(Y, float), np.array(E, float), rbar, vbar, a, P, Q)
    return P, n

def test_polygon_recursion_equals_trajectory_lp():
    rng = np.random.default_rng(1); worst = 0; empty = 0; done = 0
    for _ in range(60):
        T = int(rng.integers(15, 45)); k = int(rng.integers(1, 5)); a = 10 ** rng.uniform(-5, -3)
        D = np.sort(rng.choice(np.arange(0, T + 1), k, replace=False)); E = rng.uniform(.004, .03, k); Y = rng.normal(0, .015, k)
        b = T + int(rng.integers(1, 6)); e = b + int(rng.integers(0, 6)); m = .2 + .05 * np.sin(np.arange(b, e + 1) / 9 + rng.uniform(0, 6))
        P, n = polygon(0, T, D, Y, E, .1, .01, a)
        ref = lp.lp_window(0, T, D, Y, E, .1, .01, a, b, e, m, .01)
        if ref is None: assert n == 0; empty += 1; continue
        assert n > 0
        got = sets.window(P, n, T, b, e, m, a, .01, False)
        worst = max(worst, abs(got[0] - ref[0]), abs(got[1] - ref[1])); done += 1
    print("compared", done, "inconsistent", empty, "max |difference|", worst)
    assert done >= 30 and worst < 1e-7

def test_worked_example():
    """P* = {|r| <= 0.02, |r + 16 v| <= 0.015}: radii 0.0310 and 0.0848 against 0.0710 and 0.1248 for the box."""
    r = np.array([-.02, .02, .02, -.02]); s = np.array([-.015, -.015, .015, .015]); P = np.column_stack([r, (s - r) / 16])
    m = np.full(16, .3)
    R = lambda b, box: np.ptp(sets.window(P, 4, 0, b, b + 15, m, 5e-5, .01, box)) / 2
    assert R(1, False) == pytest.approx(.0310) and R(17, False) == pytest.approx(.0848)
    assert R(1, True) == pytest.approx(.0710) and R(17, True) == pytest.approx(.1248)

def test_endpoint_rule():
    """Corollary 1: with |second difference of m| <= a the window ends give the interval."""
    P, n = polygon(0, 20, [3, 12], [.01, .0], [.01, .01], .1, .01, 1e-4); d = np.arange(25, 41)
    m = .2 + .0001 * .5 * (d - 30.) ** 2 * .9
    L, U = sets.window(P, n, 20, 25, 40, m, 1e-4, .01, False)
    x = [sets.window(P, n, 20, q, q, m[q-25:q-24], 1e-4, .01, False) for q in (25, 40)]
    assert L == pytest.approx(min(v[0] for v in x)) and U == pytest.approx(max(v[1] for v in x))

def test_random_admissible_trajectories_are_covered():
    rng = np.random.default_rng(3); a = 2e-4; est = .01
    for _ in range(300):
        T = 40; r = rng.uniform(-.05, .05); v = rng.uniform(-.004, .004); R = []
        for d in range(T + 33): R.append(r); r += v; v += rng.uniform(-a, a) if rng.random() < .5 else a * rng.choice([-1, 1])
        D = np.array([4, 19, 33]); Y = np.array(R)[D] + rng.uniform(-est, est, 3)
        P, n = polygon(0, T, D, Y, [est] * 3, .05, .004, a); assert n > 0
        m = np.zeros(16); L, U = sets.window(P, n, T, T + 17, T + 32, m, a, est, False)
        y = R[T + int(rng.integers(17, 33))] + rng.uniform(-est, est)
        assert L - 1e-12 <= y <= U + 1e-12

def test_corners_belong_to_the_state_set():
    """Proposition 1: with observations up to T only, (max r, max v) and (min r, min v) are points of P_T, so the box loses nothing."""
    rng = np.random.default_rng(4); done = 0
    for _ in range(2000):
        T = int(rng.integers(10, 70)); k = int(rng.integers(1, 7)); D = np.sort(rng.choice(np.arange(0, T + 1), k, replace=False))
        P, n = polygon(0, T, D, rng.normal(0, .02, k), rng.uniform(.004, .04, k), .1, 10 ** rng.uniform(-4, -2), 10 ** rng.uniform(-6, -3))
        if n == 0: continue
        r, v = P[:n, 0], P[:n, 1]; done += 1
        assert v[r >= r.max() - 1e-11].max() == pytest.approx(v.max(), abs=1e-9) and v[r <= r.min() + 1e-11].min() == pytest.approx(v.min(), abs=1e-9)
    assert done > 500

def test_point_and_segment_sets_keep_both_slope_limits():
    """rho = 0 makes the initial box a point; the slope can still move both ways."""
    a, e = 9.5e-7, .022; m = np.zeros(16); P, n = polygon(0, 48, [0], [0.], [e], 0., 0., a); half = e + a * 64 * 63 / 2
    got = sets.window(P, n, 48, 49, 64, m, a, e, False); assert got == pytest.approx((-half, half), abs=1e-12)
    assert got == pytest.approx(lp.lp_window(0, 48, [0], [0.], [e], 0., 0., a, 49, 64, m, e), abs=1e-10)
    Q = np.empty((sets.MAXV, 2)); n = sets.step(np.array([[.125, -.125], [-.25, .25]]), 2, .01, Q)      # r + v constant
    assert n == 2 and np.allclose(Q[:n], [[0, -.135], [0, .26]], atol=1e-14)

def test_constant_residual_is_an_intersection_of_strips():
    """With a = 0 and no initial slope, (5)-(7) reduce to the intersection of the level box with the strips of the observations."""
    rng = np.random.default_rng(5); n = 300; T, H = 400, 48; e0, e1, rho = .03, .09, .2; many = 6
    day = np.sort(rng.integers(T - H, T + 1, (n, many)), 1).astype(np.int64); q = rng.integers(0, 2, (n, many)).astype(np.int8); y = rng.normal(0, .03, (n, many))
    seas = np.tile(.2 + .05 * np.sin(np.arange(60) / 9), (n, 1)); one = np.ones(n); wb = np.array([[T + 1, T + 17]]); we = wb + 15
    o, st, _ = sets.forecast_all(np.array([T]), wb, we, np.array([many]), day, y, q, seas, T, H, rho * one, rho / 1e12 * one, 0 * one, e0 * one, e1 * one, False, False)
    e = np.where(q == 0, e0, e1); lo = np.maximum(-rho, (y - e).max(1)); hi = np.minimum(rho, (y + e).min(1)); ok = lo <= hi
    assert 0 < ok.sum() < n and np.array_equal(st[:, 0] == 0, ok)
    for h in range(2):
        m = seas[0, wb[0, h] - T:we[0, h] - T + 1]
        assert np.allclose(o[ok, 0, h, 0], m.min() + lo[ok] - e0, atol=1e-10) and np.allclose(o[ok, 0, h, 1], m.max() + hi[ok] + e0, atol=1e-10)
