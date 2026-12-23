"""Checks on the real arrays (skipped if the data have not been fetched)."""
import json
import numpy as np, pytest
from ndvihorizon import data
if not (data.ROOT / "data/raw/dem.npz").exists(): pytest.skip("no data", allow_module_level=True)
from ndvihorizon.study import Study
TH = dict(K=1, lam=30.0, mode="global", a=3e-4, eps0=.7, ratio=2.0, H=64, nu=400)

@pytest.fixture(scope="module")
def S(): return Study()

def test_delay_1_to_13_days_gives_one_information_set(S):
    for d in range(1, 14): assert np.array_equal([(S.end + d <= T).sum() for T in S.T], S.last)

def test_inputs_precede_issue_day_and_targets_follow(S):
    for t, T in enumerate(S.T):
        L = S.last[t]; assert S.end[:L].max() + S.delay <= T and S.wb[t, 0] == T + 1
        assert (S.day[:, :L][S.q[:, :L] < 2] <= T).all()

def test_future_and_unavailable_values_do_not_change_a_forecast(S):
    t = np.nonzero(S.test)[0][40]; w = np.zeros(len(S.T), bool); w[t] = True; a = S.forecast(TH, w)
    keep = S.res.copy(); S.res[:, S.last[t]:] = 9.0; b = S.forecast(TH, w); S.res[:] = keep
    assert np.array_equal(a[0], b[0], equal_nan=True) and np.array_equal(a[1], b[1])

def test_training_quantities_ignore_later_years(S):
    assert S.start[S.good.any(0)].max() < data.day(2019)
    assert S.we[S.trn].max() < data.day(2019) and S.we[S.cal].max() <= data.day(2022) + 2 and S.wb[S.test].min() >= data.day(2022)

def test_acquisition_days_lie_in_the_window(S):
    ok = S.q < 2; off = (S.true_day - S.start)[ok]; assert off.min() >= 0 and off.max() <= 15

def test_files_produced_after_the_issue_day_are_not_used(S):
    D = data.load(); allv = {}
    for v in D["earlier"]: allv.setdefault(v["start"], []).append(v["made"])
    for s, m in zip(D["start"], D["made"]): allv.setdefault(s, []).append(int(m))
    for t in np.nonzero(S.test)[0]:
        q = S.at(t)[3]; ov = dict(S.asof.get(int(t), []))
        for i in range(S.last[t]):                       # the version used is the newest one produced by the issue day
            ex = [m for m in allv[S.start[i]] if m <= S.T[t]]; used = S.made[i] if i not in ov else ov[i] and ov[i][0]
            assert used == (max(ex) if ex else None) and (ex or (q[:, i] == 2).all())
    t, i = next((t, i) for t, L in S.asof.items() for i, v in L if v is None); assert S.end[i] > S.T[t] - 40; w = np.zeros(len(S.T), bool); w[t] = True
    a = S.forecast(TH, w); keep = S.res[:, i].copy(); S.res[:, i] = 9.0; b = S.forecast(TH, w); S.res[:, i] = keep       # the late file has no influence
    assert np.array_equal(a[0], b[0], equal_nan=True)

def test_calibration_uses_only_files_produced_by_the_first_test_issue_day(S):
    assert S.freeze == S.T[S.test].min(); t = np.nonzero(S.cal)[0]
    assert (S.made[:S.last[t].max()] <= S.freeze).all()
    for h in range(2):
        j = S.tidx[t, h]; assert not np.isfinite(S.y[:, t, h][:, (j >= 0) & (S.made[j] > S.freeze)]).any()

def test_usable_observations_are_in_time_order(S):
    """The Kalman filter and the last-value rules read the composites in file order, also where the periods overlap at the end of a year."""
    d = np.where(S.q < 2, S.day, -1); assert (np.maximum.accumulate(d, 1)[:, :-1] <= np.where(S.q < 2, S.day, 10**6)[:, 1:]).all()
